"""No external packages or downloads required for these unit tests."""
import importlib.util
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / 'benchmarks' / 'benchmark_scifact_medcpt_budget.py'
spec = importlib.util.spec_from_file_location('med_budget', SOURCE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class BudgetTests(unittest.TestCase):
    def test_rrf_half_half(self):
        self.assertEqual(mod.rrf(['a','b'], ['b','c'])[0], 'b')
        self.assertEqual(set(mod.rrf(['a','b'], ['b','c'])), {'a','b','c'})

    def test_no_labels_in_ranking(self):
        docs = [f'd{i}' for i in range(50)]
        scores = list(range(50))
        for budget in (10, 20, 40):
            ranked = mod.rank_scored_prefix(docs, scores, budget)
            self.assertEqual(len(ranked), budget)
            self.assertEqual(ranked[0], f'd{budget-1}')

    def test_metric_perfect(self):
        recall, ndcg = mod.evaluate(['d1', 'd2'], {'d1': 2, 'd2': 1})
        self.assertAlmostEqual(recall, 1.0)
        self.assertAlmostEqual(ndcg, 1.0)

    def test_metric_missed(self):
        recall, ndcg = mod.evaluate(['d2'], {'d1': 1})
        self.assertEqual((recall, ndcg), (0.0, 0.0))

    def test_same_ranking_no_recall_gain_for_budget_ten(self):
        docs = [f'd{i}' for i in range(20)]
        ranked = mod.rank_scored_prefix(docs, list(range(20)), 10)
        self.assertEqual(set(ranked), set(docs[:10]))

    def test_bootstrap_identical(self):
        d, lo, hi = mod.paired_bootstrap([.1,.2],[.1,.2], repeats=100)
        self.assertEqual((d,lo,hi), (0.0,0.0,0.0))

if __name__ == '__main__': unittest.main()
