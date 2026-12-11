"""Offline diagnostics for the sentence selection experiment."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
from benchmark_scifact_sentence_selection import (  # noqa
    conditional_stance_metrics, detection_metrics, parse_gold_groups,
    rationale_hits, select_sentence_indices,
)


class SentenceSelectionTests(unittest.TestCase):
    def test_parse_groups(self):
        self.assertEqual(parse_gold_groups('1,2;3'), [{1, 2}, {3}])
        self.assertEqual(parse_gold_groups(''), [])

    def test_select_in_source_order_not_ranking_order(self):
        scores = [
            {'SUPPORT': .15, 'REFUTE': .15},
            {'SUPPORT': .05, 'REFUTE': .90},
            {'SUPPORT': .70, 'REFUTE': .10},
        ]
        self.assertEqual(select_sentence_indices(scores, 2), [1, 2])
        self.assertEqual(select_sentence_indices(scores, 1), [1])

    def test_any_and_complete_differ(self):
        groups = [{2, 3}, {5, 6}]
        self.assertEqual(rationale_hits([2], groups), {'any': True, 'full': False})
        self.assertEqual(rationale_hits([2, 3], groups), {'any': True, 'full': True})
        self.assertEqual(rationale_hits([0], groups), {'any': False, 'full': False})

    def test_detection_counts(self):
        rows = [
            {'gold': 'SUPPORT', 'predicted': 'SUPPORT'},
            {'gold': 'REFUTE', 'predicted': 'INSUFFICIENT_EVIDENCE'},
            {'gold': 'INSUFFICIENT_EVIDENCE', 'predicted': 'SUPPORT'},
            {'gold': 'INSUFFICIENT_EVIDENCE', 'predicted': 'INSUFFICIENT_EVIDENCE'},
        ]
        m = detection_metrics(rows)
        self.assertEqual((m['tp'], m['fn'], m['fp'], m['tn']), (1, 1, 1, 1))

    def test_oracle_positive_only(self):
        rows = [
            {'gold': 'SUPPORT', 'p_support': 0.7, 'p_refute': 0.2},
            {'gold': 'REFUTE', 'p_support': 0.1, 'p_refute': 0.8},
            {'gold': 'INSUFFICIENT_EVIDENCE', 'p_support': 0.9, 'p_refute': 0.02},
        ]
        self.assertEqual(conditional_stance_metrics(rows)['accuracy'], 1.0)


if __name__ == '__main__':
    unittest.main()
