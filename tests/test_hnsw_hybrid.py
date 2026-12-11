import math
from pathlib import Path
import random
import tempfile
import unittest

from splotdb import SplotDB


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "retrieval.db"
        self.db = SplotDB(self.path)
        self.db.create_collection("research", 3)
        self.db.upsert("research", "ivf", "Ocena pęcherzyków jajnikowych w IVF", [1, 0, 0], {"topic": "IVF"})
        self.db.upsert("research", "methods", "Metody analizy danych klinicznych", [0.8, 0.2, 0], {"topic": "IVF"})
        self.db.upsert("research", "economic", "Raport ekonomiczny o gospodarce", [0, 1, 0], {"topic": "finance"})

    def tearDown(self):
        self.db.close()
        self.directory.cleanup()

    def test_hnsw_persists_and_invalidates_after_update(self):
        self.assertFalse(self.db.hnsw_status("research")["built"])
        self.db.build_hnsw("research", m=4, ef_construction=16)
        self.assertTrue(self.db.hnsw_status("research")["fresh"])
        self.assertEqual(self.db.search_approx("research", [1, 0, 0])[0]["id"], "ivf")

        self.db.close()
        self.db = SplotDB(self.path)
        self.assertEqual(self.db.search_approx("research", [1, 0, 0])[0]["id"], "ivf")
        self.db.upsert("research", "new", "new", [1, 0, 0])
        self.assertFalse(self.db.hnsw_status("research")["fresh"])
        with self.assertRaisesRegex(RuntimeError, "stale"):
            self.db.search_approx("research", [1, 0, 0])
        self.assertEqual(self.db.search_hybrid("research", [1, 0, 0], "pęcherzyków")[0]["id"], "ivf")

    def test_bm25_and_hybrid_graph(self):
        self.assertEqual(self.db.search_keyword("research", "pęcherzyków")[0]["id"], "ivf")
        self.db.connect("research", "ivf", "economic", "cites", {"page": 5})
        self.db.build_hnsw("research", m=4, ef_construction=16)
        results = self.db.search_hybrid("research", [1, 0, 0], "pęcherzyków", limit=3)
        self.assertEqual(results[0]["id"], "ivf")
        linked = next(result for result in results if result["id"] == "economic")
        self.assertIn("graph", linked["signals"])
        self.assertEqual({k: linked["linked_from"][0][k] for k in ("id", "relation")}, {"id": "ivf", "relation": "cites"})
        self.assertFalse(linked["linked_from"][0]["verified"]); self.assertNotIn("graph_bonus", linked["signals"])
        filtered = self.db.search_keyword("research", "ekonomiczny", where={"topic": "IVF"})
        self.assertEqual(filtered, [])

    def test_full_text_search_tracks_updates_and_deletions(self):
        self.db.upsert("research", "change", "Alfa unikalnytermin", [0, 0, 1])
        self.assertEqual(self.db.search_keyword("research", "unikalnytermin")[0]["id"], "change")
        self.db.upsert("research", "change", "Beta nowytermin", [0, 0, 1])
        self.assertEqual(self.db.search_keyword("research", "unikalnytermin"), [])
        self.assertEqual(self.db.search_keyword("research", "nowytermin")[0]["id"], "change")
        self.db.delete("research", "change")
        self.assertEqual(self.db.search_keyword("research", "nowytermin"), [])

    def test_small_synthetic_ann_recall(self):
        self.db.create_collection("vectors", 16)
        rng = random.Random(42)
        vectors = [[rng.gauss(0, 1) for _ in range(16)] for _ in range(150)]
        for i, vector in enumerate(vectors):
            self.db.upsert("vectors", f"doc-{i:03}", "data", vector)
        self.db.build_hnsw("vectors", m=12, ef_construction=80, seed=42)
        overlaps = []
        for query in vectors[::15]:
            exact = {result["id"] for result in self.db.search("vectors", query, limit=5)}
            approx = {result["id"] for result in self.db.search_approx("vectors", query, limit=5, ef_search=64)}
            overlaps.append(len(exact & approx) / 5)
        self.assertGreaterEqual(sum(overlaps) / len(overlaps), 0.80)

    def test_rare_metadata_filter_never_drops_matching_document(self):
        self.db.create_collection("cohorts", 8)
        rng = random.Random(17)
        query = [rng.gauss(0, 1) for _ in range(8)]
        # The rare record is *last* in vector relevance and cannot survive
        # ordinary ANN post-filtering of the closest candidates.
        self.db.upsert("cohorts", "rare", "exclusive evidence", [-v for v in query], {"cohort": "rare"})
        for i in range(400):
            self.db.upsert("cohorts", f"common-{i}", "other evidence",
                           [rng.gauss(0, 1) for _ in range(8)], {"cohort": "common"})
        self.db.build_hnsw("cohorts", m=8, ef_construction=60)
        matched = self.db.search_approx("cohorts", query, where={"cohort": "rare"})
        self.assertEqual([item["id"] for item in matched], ["rare"])
        hybrid = self.db.search_hybrid("cohorts", query, "", where={"cohort": "rare"})
        self.assertEqual(hybrid[0]["id"], "rare")
        self.assertIn("exact_filtered", hybrid[0]["signals"])

    def test_bm25_rare_metadata_filter_scans_beyond_1000(self):
        self.db.create_collection("many", 2)
        for i in range(1001):
            self.db.upsert("many", f"common-{i}", "sharedterm", [1, 0], {"cohort": "common"})
        self.db.upsert("many", "rare-last", "sharedterm", [0, 1], {"cohort": "rare"})
        matches = self.db.search_keyword("many", "sharedterm", where={"cohort": "rare"})
        self.assertEqual([item["id"] for item in matches], ["rare-last"])

    def test_citation_does_not_create_relevance_feedback(self):
        self.db.create_collection("citations", 2)
        self.db.upsert("citations", "A", "relevant", [1, 0])
        self.db.upsert("citations", "B", "opposite", [-1, 0])
        self.db.upsert("citations", "C", "similar", [0.9, 0.1])
        self.db.connect("citations", "A", "B", "cites")
        self.db.connect("citations", "B", "A", "cites")
        ranked = self.db.search_hybrid("citations", [1, 0], "", limit=3, graph_weight=1.0)
        self.assertEqual([row["id"] for row in ranked], ["A", "C", "B"])
        self.assertTrue(any(link["id"] == "B" for link in ranked[0]["evidence_links"]))


if __name__ == "__main__":
    unittest.main()
