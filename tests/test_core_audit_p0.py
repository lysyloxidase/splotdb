"""Regression tests for audit P0 claims C1-C8 in splotdb/core.py."""

from pathlib import Path
import sqlite3
import struct
import tempfile
import unittest
from unittest.mock import patch

from splotdb import SplotDB
from splotdb.core import HNSWIndexMissing, HNSWIndexStale
from splotdb.hnsw import HNSWIndex


class AuditBase(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "audit.sqlite"
        self.db = SplotDB(self.path)

    def tearDown(self):
        self.db.close()
        self.directory.cleanup()

    def legacy_db(self, name="legacy.sqlite"):
        """A v0.2-style database: no provenance columns, old FTS trigger."""
        path = Path(self.directory.name) / name
        with SplotDB(path) as db:
            db.create_collection("c", 2)
            db.upsert("c", "a", "alpha", [1, 0])
            db.upsert("c", "b", "beta", [0, 1])
        with sqlite3.connect(path) as conn:
            conn.executescript(
                """DROP TABLE links; DROP TABLE hnsw_indexes;
                   CREATE TABLE links (collection TEXT NOT NULL, source_id TEXT NOT NULL,
                       target_id TEXT NOT NULL, relation TEXT NOT NULL, properties TEXT NOT NULL DEFAULT '{}',
                       PRIMARY KEY (collection, source_id, target_id, relation));
                   CREATE TABLE hnsw_indexes (collection TEXT PRIMARY KEY, revision INTEGER NOT NULL,
                       graph BLOB NOT NULL, built_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
                   ALTER TABLE collections DROP COLUMN embedding_space;
                   DROP TRIGGER documents_fts_update;
                   CREATE TRIGGER documents_fts_update AFTER UPDATE ON documents BEGIN
                       DELETE FROM documents_fts WHERE rowid = old.rowid;
                       INSERT INTO documents_fts(rowid, collection, id, text)
                       VALUES (new.rowid, new.collection, new.id, new.text);
                   END;
                   DELETE FROM schema_state WHERE key='fts_update_trigger_v2';
                   INSERT INTO links VALUES ('c', 'a', 'b', 'supports', '{"verification": "curated"}');"""
            )
        return path


class EmbeddingSpaceTests(AuditBase):  # C1
    def test_collection_records_and_enforces_embedding_space(self):
        created = self.db.create_collection("c", 2, embedding_space="model-A@1")
        self.assertEqual(created["embedding_space"], "model-A@1")
        self.db.create_collection("c", 2, embedding_space="model-A@1")
        self.db.create_collection("c", 2)
        with self.assertRaisesRegex(ValueError, "embedding_space"):
            self.db.create_collection("c", 2, embedding_space="model-B@1")
        self.assertEqual(self.db.list_collections(),
                         [{"name": "c", "dimensions": 2, "embedding_space": "model-A@1"}])
        self.assertEqual(self.db.stats("c")["embedding_space"], "model-A@1")

    def test_mismatched_space_is_rejected_everywhere(self):
        self.db.create_collection("c", 2, embedding_space="model-A@1")
        self.db.upsert("c", "a", "alpha", [1, 0], embedding_space="model-A@1")
        self.db.upsert("c", "b", "beta", [0, 1])
        self.db.build_hnsw("c")
        for call in (
            lambda s: self.db.search("c", [1, 0], embedding_space=s),
            lambda s: self.db.search_approx("c", [1, 0], embedding_space=s),
            lambda s: self.db.search_hybrid("c", [1, 0], "alpha", embedding_space=s),
            lambda s: self.db.upsert("c", "x", "x", [1, 1], embedding_space=s),
        ):
            with self.assertRaisesRegex(ValueError, "does not match"):
                call("model-B@1")
            call("model-A@1")
        self.assertEqual(self.db.search("c", [1, 0], embedding_space="model-A@1")[0]["id"], "a")

    def test_legacy_collection_is_null_and_adopts_first_space(self):
        path = self.legacy_db()
        with SplotDB(path) as db:
            self.assertIsNone(db.list_collections()[0]["embedding_space"])
            db.search("c", [1, 0], embedding_space="anything")  # unknown space: cannot check
            self.assertEqual(db.create_collection("c", 2, embedding_space="m@1")["embedding_space"], "m@1")
            with self.assertRaises(ValueError):
                db.search("c", [1, 0], embedding_space="other")


class HybridFallbackTests(AuditBase):  # C2, C6
    def setUp(self):
        super().setUp()
        self.db.create_collection("c", 2)
        for i in range(6):
            self.db.upsert("c", f"d{i}", f"alpha {i}", [1, i / 5])

    def test_generator_survives_missing_and_stale_index(self):
        expected = [r["id"] for r in self.db.search_hybrid("c", [1, 0.1], "alpha", limit=3)]
        result = self.db.search_hybrid("c", (x for x in [1, 0.1]), "alpha", limit=3)
        self.assertEqual([r["id"] for r in result], expected)
        self.assertEqual(result[0]["vector_fallback"], "index_missing")
        self.db.build_hnsw("c")
        self.db.upsert("c", "d0", "alpha 0", [1, 0])
        result = self.db.search_hybrid("c", iter([1, 0.1]), "alpha", limit=3)
        self.assertEqual([r["id"] for r in result], expected)
        self.assertEqual(result[0]["vector_fallback"], "index_stale")
        self.assertIn("exact", result[0]["signals"])
        self.db.build_hnsw("c")
        fresh = self.db.search_hybrid("c", iter([1, 0.1]), "alpha", limit=3)
        self.assertIn("hnsw", fresh[0]["signals"])
        self.assertNotIn("vector_fallback", fresh[0])
        self.assertEqual(self.db.search_approx("c", iter([1, 0.1]), limit=1)[0]["id"], expected[0])

    def test_loader_raises_dedicated_backward_compatible_errors(self):
        with self.assertRaises(HNSWIndexMissing):
            self.db.search_approx("c", [1, 0])
        self.db.build_hnsw("c")
        self.db.upsert("c", "new", "new", [0, 1])
        with self.assertRaises(HNSWIndexStale):
            self.db.search_approx("c", [1, 0])
        self.assertTrue(issubclass(HNSWIndexMissing, LookupError))
        self.assertTrue(issubclass(HNSWIndexStale, RuntimeError))

    def test_unrelated_ann_errors_are_not_masked_as_fallback(self):
        self.db.build_hnsw("c")
        for error in (IndexError("bug"), RecursionError("bug"), KeyError("bug")):
            with patch.object(HNSWIndex, "search", side_effect=error):
                with self.assertRaises(type(error)):
                    self.db.search_hybrid("c", [1, 0], "alpha")


class HNSWGenerationTests(AuditBase):  # C3
    def test_rebuild_through_other_connection_at_same_revision_is_picked_up(self):
        self.db.create_collection("c", 2)
        for i in range(20):
            self.db.upsert("c", f"d{i}", "x", [1, i])
        self.db.build_hnsw("c", m=16, seed=42)
        self.db.search_approx("c", [1, 0])
        with SplotDB(self.path) as other:
            other.build_hnsw("c", m=4, seed=7)
        index = self.db._load_hnsw("c")
        self.assertEqual((index.m, index.seed), (4, 7))
        self.assertEqual(self.db.hnsw_status("c")["generation"], 2)

    def test_legacy_hnsw_table_is_migrated(self):
        path = self.legacy_db()
        with SplotDB(path) as db:
            self.assertEqual(db.build_hnsw("c")["generation"], 1)
            self.assertEqual(db.search_approx("c", [1, 0], limit=1)[0]["id"], "a")


class StrictMetadataFilterTests(AuditBase):  # C4
    def test_booleans_do_not_match_numbers(self):
        self.db.create_collection("c", 2)
        for doc_id, value in (("bool_true", True), ("int_one", 1), ("float_one", 1.0),
                              ("bool_false", False), ("int_zero", 0)):
            self.db.upsert("c", doc_id, "term", [1, 0], {"treated": value})
        self.db.upsert("c", "nested", "term", [1, 0], {"arms": [1, 0], "dose": {"on": True}})
        self.db.build_hnsw("c")
        searches = {
            "search": lambda w: self.db.search("c", [1, 0], limit=10, where=w),
            "approx": lambda w: self.db.search_approx("c", [1, 0], limit=10, where=w),
            "keyword": lambda w: self.db.search_keyword("c", "term", limit=10, where=w),
            "hybrid": lambda w: self.db.search_hybrid("c", [1, 0], "term", limit=10, where=w),
        }
        cases = [
            ({"treated": True}, {"bool_true"}),
            ({"treated": False}, {"bool_false"}),
            ({"treated": 1}, {"int_one", "float_one"}),
            ({"treated": 0}, {"int_zero"}),
            ({"arms": [True, False]}, set()),
            ({"arms": [1, 0]}, {"nested"}),
            ({"arms": (1, 0)}, {"nested"}),
            ({"dose": {"on": 1}}, set()),
            ({"dose": {"on": True}}, {"nested"}),
        ]
        for name, search in searches.items():
            for where, expected in cases:
                with self.subTest(search=name, where=where):
                    self.assertEqual({r["id"] for r in search(where)}, expected)


class FtsTriggerTests(AuditBase):  # C5
    def fts_segments(self, db):
        return db._conn.execute("SELECT count(*) FROM documents_fts_data").fetchone()[0]

    def test_metadata_update_does_not_reindex_fts(self):
        self.db.create_collection("c", 2)
        self.db.upsert("c", "a", "alpha beta", [1, 0])
        before = self.db.search_keyword("c", "alpha")
        segments = self.fts_segments(self.db)
        self.db.update_metadata("c", "a", {"retracted": True})
        self.db.upsert("c", "a", "alpha beta", [0, 1], {"retracted": True})  # same text
        self.assertEqual(self.fts_segments(self.db), segments)
        self.assertEqual([(r["id"], r["lexical_score"]) for r in self.db.search_keyword("c", "alpha")],
                         [(r["id"], r["lexical_score"]) for r in before])
        self.db.upsert("c", "a", "gamma", [0, 1])
        self.assertEqual(self.db.search_keyword("c", "alpha"), [])
        self.assertEqual(self.db.search_keyword("c", "gamma")[0]["id"], "a")

    def test_existing_database_trigger_is_replaced(self):
        path = self.legacy_db()
        with SplotDB(path) as db:
            sql = db._conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='trigger' AND name='documents_fts_update'"
            ).fetchone()[0]
            self.assertIn("UPDATE OF text, collection, id", sql)
            segments = self.fts_segments(db)
            db.update_metadata("c", "a", {"x": 1})
            self.assertEqual(self.fts_segments(db), segments)
            db.upsert("c", "a", "renamed", [1, 0])
            self.assertEqual(db.search_keyword("c", "renamed")[0]["id"], "a")
            self.assertEqual(db.search_keyword("c", "alpha"), [])


class EvidenceEdgeTests(AuditBase):  # C7, C8
    def setUp(self):
        super().setUp()
        self.db.create_collection("c", 2)
        self.db.upsert("c", "q", "query doc", [1, 0])
        self.db.upsert("c", "b", "second doc", [0.9, 0.3])
        self.db.upsert("c", "a", "third doc", [0.8, 0.6])

    def ranking(self):
        return [r["id"] for r in self.db.search_hybrid("c", [1, 0], "", limit=3, graph_weight=1.0)]

    def assertBoosted(self):
        ranking = self.ranking()
        self.assertLess(ranking.index("a"), ranking.index("b"), ranking)

    def link(self, seed_id="q", other_id="a"):
        rows = self.db.search_hybrid("c", [1, 0], "", limit=3, graph_weight=1.0)
        seed = next(r for r in rows if r["id"] == seed_id)
        return next(l for l in seed["evidence_links"] if l["id"] == other_id)

    def test_unverified_supportive_edges_give_no_bonus(self):
        baseline = self.ranking()
        self.assertEqual(baseline, ["q", "b", "a"])
        for properties in (None, {"verified": False, "status": "rejected"}, {"verification": "pending"},
                           {"verification": True}):
            with self.subTest(properties=properties):
                self.db.connect("c", "q", "a", "SUPPORTS", properties)
                self.assertEqual(self.ranking(), baseline)
                self.assertFalse(self.link()["verified"])

    def test_curated_supportive_edge_is_boosted(self):
        self.db.connect("c", "q", "a", "supports", {"verification": "curated", "curator": "x"})
        self.assertBoosted()
        self.assertTrue(self.link()["verified"])

    def test_content_change_makes_edge_stale_and_removes_bonus(self):
        self.db.connect("c", "q", "a", "supports", {"verification": "verified"})
        self.db.upsert("c", "a", "third doc", [0.8, 0.6])  # identical text keeps the edge
        self.assertFalse(self.db.neighbors("c", "a")[0]["stale"])
        self.assertBoosted()
        self.db.upsert("c", "a", "third doc RETRACTED", [0.8, 0.6])
        self.assertTrue(self.db.neighbors("c", "a")[0]["stale"])
        self.assertTrue(self.db.neighbors("c", "q", "out")[0]["stale"])
        self.assertEqual(self.ranking(), ["q", "b", "a"])
        link = self.link()
        self.assertTrue(link["stale"])
        self.assertFalse(link["verified"])
        self.db.connect("c", "q", "a", "supports", {"verification": "verified"})  # re-asserted
        self.assertFalse(self.db.neighbors("c", "a")[0]["stale"])
        self.assertBoosted()

    def test_legacy_links_are_not_stale_but_unverified(self):
        path = self.legacy_db()
        with SplotDB(path) as db:
            edge = db.neighbors("c", "a")[0]
            self.assertFalse(edge["stale"])
            self.assertEqual(edge["properties"], {"verification": "curated"})
            rows = db.search_hybrid("c", [1, 0], "", limit=2, graph_weight=1.0)
            link = next(l for l in rows[0]["evidence_links"] if l["id"] == "b")
            self.assertFalse(link["verified"])
            self.assertFalse(link["stale"])



class ReviewFollowUps(AuditBase):
    """Second-round review of the P0 fixes: concurrent migration, mixed-version rebuilds, explanations, HTTP."""

    def test_concurrent_legacy_open_tolerates_duplicate_column(self):
        path = self.legacy_db()

        class RacingConnection:
            # Pretend the column is absent (as seen before another process added it) to force the ALTER.
            def __init__(self, real): self.real = real
            def execute(self, sql, *args):
                return iter(()) if sql.startswith("PRAGMA table_info") else self.real.execute(sql, *args)
        with SplotDB(path) as db:
            real = db._conn
            db._conn = RacingConnection(real)
            try:
                db._add_column("collections", "embedding_space", "TEXT")   # already added: tolerated
                with self.assertRaises(sqlite3.OperationalError):
                    db._add_column("no_such_table", "x", "TEXT")           # other errors still raise
            finally:
                db._conn = real

    def test_rebuild_by_older_code_bumps_generation(self):
        self.db.create_collection("c", 2)
        for i in range(6):
            self.db.upsert("c", f"d{i}", f"doc {i}", [1, i / 10])
        self.db.build_hnsw("c", m=4, ef_construction=16)
        before = self.db.hnsw_status("c")["generation"]
        with sqlite3.connect(self.path) as other:   # an older SplotDB rewrites the graph without touching generation
            other.execute("UPDATE hnsw_indexes SET graph = graph WHERE collection='c'")
        self.assertEqual(self.db.hnsw_status("c")["generation"], before + 1)
        self.db.build_hnsw("c", m=4, ef_construction=16)   # new code still counts exactly once
        self.assertEqual(self.db.hnsw_status("c")["generation"], before + 2)

    def graph_db(self):
        self.db.create_collection("c", 2)
        self.db.upsert("c", "q", "query doc", [1, 0])
        self.db.upsert("c", "b", "second", [0.6, 0.8])
        self.db.upsert("c", "a", "third", [0, 1])

    def linked(self, doc_id="a"):
        rows = self.db.search_hybrid("c", [1, 0], "", limit=3, graph_weight=1.0)
        return next(r for r in rows if r["id"] == doc_id)

    def test_linked_from_reports_verification_staleness_and_bonus(self):
        self.graph_db()
        self.db.connect("c", "q", "a", "supports", {"verification": "verified"})
        row = self.linked()
        self.assertEqual(row["linked_from"][0], {"id": "q", "relation": "supports", "direction": "out", "verified": True, "stale": False})
        self.assertIn("graph_bonus", row["signals"])
        self.db.upsert("c", "q", "query doc, revised", [1, 0])   # content change makes the edge stale
        row = self.linked()
        self.assertTrue(row["linked_from"][0]["stale"]); self.assertFalse(row["linked_from"][0]["verified"])
        self.assertNotIn("graph_bonus", row["signals"])

    def test_http_forwards_embedding_space(self):
        import json
        import threading
        from http.server import ThreadingHTTPServer
        from urllib.error import HTTPError
        from urllib.request import Request, urlopen
        from splotdb.server import make_handler
        handler = make_handler(Path(self.directory.name) / "api.sqlite", token="t")
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        def post(route, body):
            req = Request(f"http://127.0.0.1:{server.server_port}{route}", data=json.dumps(body).encode(),
                          headers={"Authorization": "Bearer t", "Content-Type": "application/json"})
            return urlopen(req, timeout=10)
        try:
            post("/collections", {"name": "c", "dimensions": 2, "embedding_space": "model-a"})
            post("/documents", {"collection": "c", "id": "x", "text": "t", "embedding": [1, 0], "embedding_space": "model-a"})
            for route, body in (("/documents", {"collection": "c", "id": "y", "text": "t", "embedding": [1, 0]}),
                                ("/search", {"collection": "c", "embedding": [1, 0]}),
                                ("/search/hybrid", {"collection": "c", "embedding": [1, 0], "query_text": "t"})):
                with self.subTest(route=route), self.assertRaises(HTTPError) as caught:
                    post(route, {**body, "embedding_space": "model-b"})
                self.assertEqual(caught.exception.code, 400)
        finally:
            server.shutdown(); server.server_close(); handler.close_database()

if __name__ == "__main__":
    unittest.main()
