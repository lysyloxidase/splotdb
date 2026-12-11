"""Offline regression tests for the SciFact benchmark data and statistics."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from benchmarks.benchmark_scifact_biomedical import (
    load_scifact,
    measure_methods,
    paired_bootstrap,
    relevance_metrics,
    safe_extract,
    text_for_embedding,
)


class SciFactBenchmarkTests(unittest.TestCase):
    def test_ndcg_and_recall(self):
        labels = {"relevant-a": 1, "relevant-b": 1, "noise": 0}
        recall, ndcg = relevance_metrics(["relevant-a", "noise"], labels, k=2)
        self.assertAlmostEqual(recall, 0.5)
        self.assertGreater(ndcg, 0)
        self.assertLess(ndcg, 1)

    def test_perfect_ranking(self):
        recall, ndcg = relevance_metrics(["doc-2", "doc-1"],
                                         {"doc-1": 1, "doc-2": 2}, k=2)
        self.assertEqual(recall, 1.0)
        self.assertAlmostEqual(ndcg, 1.0)

    def test_paired_ci_identical(self):
        delta, low, high = paired_bootstrap([0.25, 0.5, 1.0], [0.25, 0.5, 1.0])
        self.assertEqual((delta, low, high), (0.0, 0.0, 0.0))

    def test_article_title_and_abstract(self):
        self.assertEqual(text_for_embedding({"title": "Title", "text": "Abstract"}),
                         "Title\nAbstract")

    def test_loading_uses_only_test_qrels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "qrels").mkdir()
            (root / "corpus.jsonl").write_text(
                json.dumps({"_id": "d1", "title": "Article", "text": "Text"}) + "\n",
                encoding="utf-8")
            (root / "queries.jsonl").write_text(
                json.dumps({"_id": "q1", "text": "Claim"}) + "\n",
                encoding="utf-8")
            (root / "qrels" / "test.tsv").write_text(
                "query-id\tcorpus-id\tscore\nq1\td1\t1\n", encoding="utf-8")
            docs, queries, qrels, query_ids = load_scifact(root)
            self.assertEqual(query_ids, ["q1"])
            self.assertEqual(qrels["q1"]["d1"], 1)
            self.assertEqual(queries["q1"], "Claim")
            self.assertEqual(len(docs), 1)

    def test_zip_path_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zip_path = root / "unsafe.zip"
            with zipfile.ZipFile(zip_path, "w") as output:
                output.writestr("../escape.txt", "not allowed")
            with zipfile.ZipFile(zip_path) as archive:
                with self.assertRaises(ValueError):
                    safe_extract(archive, root / "data")
            self.assertFalse((root / "escape.txt").exists())

    def test_method_comparison_keeps_query_pairs_aligned(self):
        class FakeDatabase:
            def search_approx(self, *args, **kwargs):
                return [{"id": "dense"}]

            def search_keyword(self, *args, **kwargs):
                return [{"id": "lexical"}]

            def search_hybrid(self, *args, vector_weight, **kwargs):
                return [{"id": "dense" if vector_weight == 0.7 else "lexical"}]

        query_ids = ["q1", "q2"]
        queries = {"q1": "Claim one", "q2": "Claim two"}
        qrels = {"q1": {"dense": 1}, "q2": {"lexical": 1}}
        results = measure_methods(FakeDatabase(), queries, qrels,
                                  query_ids, [[1.0], [0.0]])
        self.assertEqual(set(results),
                         {"HNSW", "BM25", "HYBRID_70_30", "HYBRID_50_50"})
        for rows in results.values():
            self.assertEqual([row["query_id"] for row in rows], query_ids)
        self.assertEqual(results["HYBRID_50_50"][1]["recall_at_10"], 1.0)


if __name__ == "__main__":
    unittest.main()
