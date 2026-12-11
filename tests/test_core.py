import hashlib
import math
from pathlib import Path
import sqlite3
import struct
import tempfile
import unittest

from splotdb import SplotDB, hash_embed


class DatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "database.sqlite"
        self.db = SplotDB(self.path)
        self.db.create_collection("papers", 3)

    def tearDown(self) -> None:
        self.db.close()
        self.directory.cleanup()

    def test_vector_search_order_and_metadata_filter(self) -> None:
        self.db.upsert("papers", "a", "first", [1, 0, 0], {"topic": "science"})
        self.db.upsert("papers", "b", "second", [0, 1, 0], {"topic": "math"})
        self.db.upsert("papers", "c", "third", [-1, 0, 0], {"topic": "science"})
        matches = self.db.search("papers", [4, 0, 0])
        self.assertEqual([x["id"] for x in matches], ["a", "b", "c"])
        self.assertEqual([x["score"] for x in matches], [1.0, 0.0, -1.0])
        filtered = self.db.search("papers", [1, 0, 0], where={"topic": "science"})
        self.assertEqual([x["id"] for x in filtered], ["a", "c"])

    def test_persistence_and_upsert(self) -> None:
        self.db.upsert("papers", "a", "old", [1, 0, 0])
        self.db.upsert("papers", "a", "new", [0, 1, 0], {"year": 2026})
        self.db.close()
        self.db = SplotDB(self.path)
        self.assertEqual(self.db.stats("papers")["documents"], 1)
        self.assertEqual(self.db.get("papers", "a")["text"], "new")
        self.assertEqual(self.db.search("papers", [0, 1, 0])[0]["score"], 1.0)

    def test_links_are_saved_and_cascade_on_delete(self) -> None:
        self.db.upsert("papers", "source", "source", [1, 0, 0])
        self.db.upsert("papers", "target", "target", [0, 1, 0])
        self.db.connect("papers", "source", "target", "cites", {"page": 4})
        self.assertEqual(self.db.stats("papers")["links"], 1)
        self.assertEqual(self.db.neighbors("papers", "source")[0]["properties"], {"page": 4})
        self.assertEqual(self.db.neighbors("papers", "target", "in")[0]["source_id"], "source")
        self.db.delete("papers", "target")
        self.assertEqual(self.db.neighbors("papers", "source"), [])

    def test_dimension_mismatch_and_bad_vectors(self) -> None:
        with self.assertRaises(ValueError):
            self.db.create_collection("papers", 4)
        for vector in ([1, 0], [0, 0, 0], [math.nan, 0, 1], [math.inf, 0, 1], [True, 0, 1]):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                self.db.upsert("papers", "id", "text", vector)

    def test_bad_metadata_and_unknown_documents(self) -> None:
        with self.assertRaises(ValueError):
            self.db.upsert("papers", "a", "text", [1, 0, 0], {"bad": object()})
        with self.assertRaises(KeyError):
            self.db.get("papers", "missing")

    def test_hashing_is_deterministic(self) -> None:
        self.assertEqual(hash_embed("praca naukowa"), hash_embed("praca naukowa"))
        self.assertNotEqual(hash_embed("praca naukowa"), hash_embed("inna fraza"))
        self.assertAlmostEqual(math.sqrt(sum(x*x for x in hash_embed("praca naukowa"))), 1.0)

    def test_exact_ranking_uses_full_precision_before_rounding(self):
        self.db.upsert("papers", "a", "almost", [1, .0007, 0])
        self.db.upsert("papers", "z", "exact", [1, 0, 0])
        self.assertEqual(self.db.search("papers", [1, 0, 0], limit=1)[0]["id"], "z")

    def test_metadata_update_preserves_vector_and_fresh_hnsw(self):
        self.db.upsert("papers", "a", "original", [1, 2, 3], {"old": True})
        self.db.build_hnsw("papers")
        before = self.db.get("papers", "a", include_embedding=True)
        revision = self.db.hnsw_status("papers")["revision"]
        self.db.update_metadata("papers", "a", {"retracted": True})
        after = self.db.get("papers", "a", include_embedding=True)
        self.assertEqual(after["metadata"], {"retracted": True})
        for key in ("embedding", "text", "content_sha256"):
            self.assertEqual(before[key], after[key])
        self.assertTrue(self.db.hnsw_status("papers")["fresh"])
        self.assertEqual(self.db.hnsw_status("papers")["revision"], revision)
        self.assertTrue(self.db.search_approx("papers", [1, 2, 3])[0]["metadata"]["retracted"])
        with self.assertRaises(KeyError):
            self.db.update_metadata("papers", "absent", {})

    def test_null_filter_requires_present_metadata_key(self):
        self.db.upsert("papers", "missing", "example", [1, 0, 0])
        self.db.upsert("papers", "null", "example", [1, 0, 0], {"cohort": None})
        for search in (
            lambda: self.db.search("papers", [1, 0, 0], where={"cohort": None}),
            lambda: self.db.search_approx("papers", [1, 0, 0], where={"cohort": None}),
            lambda: self.db.search_keyword("papers", "example", where={"cohort": None}),
            lambda: self.db.search_hybrid("papers", [1, 0, 0], "example", where={"cohort": None}),
        ):
            self.assertEqual([row["id"] for row in search()], ["null"])

    def test_migration_of_old_documents_to_fts(self) -> None:
        old_path = Path(self.directory.name) / "legacy.sqlite"
        with sqlite3.connect(old_path) as previous:
            previous.executescript(
                """CREATE TABLE collections (name TEXT PRIMARY KEY, dimensions INTEGER NOT NULL,
                       created_at TEXT DEFAULT CURRENT_TIMESTAMP);
                   CREATE TABLE documents (collection TEXT NOT NULL, id TEXT NOT NULL,
                       text TEXT NOT NULL, metadata TEXT NOT NULL, vector BLOB NOT NULL,
                       created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                       updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                       PRIMARY KEY(collection, id));"""
            )
            previous.execute("INSERT INTO collections(name, dimensions) VALUES ('legacy', 3)")
            previous.execute(
                "INSERT INTO documents(collection, id, text, metadata, vector) VALUES (?, ?, ?, ?, ?)",
                ("legacy", "old", "Stare badanie IVF", "{}", struct.pack("<3f", 1.0, 0.0, 0.0)),
            )
        with SplotDB(old_path) as upgraded:
            self.assertEqual(upgraded.search_keyword("legacy", "badanie")[0]["id"], "old")
            self.assertEqual(upgraded.hnsw_status("legacy")["revision"], 0)
            self.assertEqual(
                upgraded.get("legacy", "old")["content_sha256"],
                hashlib.sha256("Stare badanie IVF".encode()).hexdigest(),
            )


if __name__ == "__main__":
    unittest.main()
