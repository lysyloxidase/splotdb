"""Regression tests for hybrid lexical coverage without the NFCorpus dataset."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from splotdb.core import SplotDB


def hit(doc_id):
    return {"id": doc_id, "text": doc_id, "metadata": {}}


class HybridLexicalReserveTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.db = SplotDB(Path(self.directory.name) / "test.db")
        self.vectors = [hit(f"vector-{i}") for i in range(10)]
        self.keywords = [hit("bm25-exact-match")]

    def tearDown(self):
        self.db.close()
        self.directory.cleanup()

    def search(self, **kwargs):
        with (patch.object(self.db, "search_approx", return_value=self.vectors),
              patch.object(self.db, "search_keyword", return_value=self.keywords)):
            return self.db.search_hybrid(
                "biomedical", [1.0, 0.0], "kohlrabi", limit=10,
                vector_weight=0.7, expand_graph=False, **kwargs,
            )

    def test_default_preserves_original_ranked_rrf(self):
        results = self.search()
        self.assertEqual([item["id"] for item in results],
                         [item["id"] for item in self.vectors])

    def test_one_keyword_result_is_not_lost(self):
        results = self.search(min_keyword_results=1)
        identifiers = [item["id"] for item in results]
        self.assertEqual(len(identifiers), 10)
        self.assertEqual(len(set(identifiers)), 10)
        self.assertIn("bm25-exact-match", identifiers)
        self.assertEqual(identifiers[-1], "bm25-exact-match")
        self.assertIn("bm25", results[-1]["signals"])

    def test_two_keyword_results_are_preserved(self):
        self.keywords.append(hit("bm25-second-match"))
        identifiers = [item["id"] for item in self.search(min_keyword_results=2)]
        self.assertEqual(len(identifiers), 10)
        self.assertIn("bm25-exact-match", identifiers)
        self.assertIn("bm25-second-match", identifiers)

    def test_missing_keyword_results_do_not_reduce_vector_results(self):
        self.keywords.clear()
        identifiers = [item["id"] for item in self.search(min_keyword_results=1)]
        self.assertEqual(identifiers, [item["id"] for item in self.vectors])

    def test_invalid_reserves_raise(self):
        for bad in (-1, 11, True, 0.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.search(min_keyword_results=bad)


if __name__ == "__main__":
    unittest.main()
