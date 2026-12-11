import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
from evaluate_evidence_v03 import (
    attach_ai_diagnostics, build_review_queue, paired_comparison, score_explicit,
    score_official, score_unannotated, validate_inputs, write_csv, run
)


class EvidenceEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {'claim_id': 'c1', 'doc_id': 'd1', 'gold': 'SUPPORT', 'old_selected': 'SUPPORT',
             'new_selected': 'REFUTE', 'new_uncertain': 'UNCERTAIN', 'p_evidence_uncalibrated': '0.9',
             'claim': 'x', 'abstract': 'a'},
            {'claim_id': 'c2', 'doc_id': 'd2', 'gold': 'REFUTE', 'old_selected': 'SUPPORT',
             'new_selected': 'REFUTE', 'new_uncertain': 'REFUTE', 'p_evidence_uncalibrated': '0.7',
             'claim': 'y', 'abstract': 'b'},
            {'claim_id': 'c3', 'doc_id': 'd3', 'gold': 'INSUFFICIENT_EVIDENCE', 'old_selected': 'SUPPORT',
             'new_selected': 'SUPPORT', 'new_uncertain': 'UNCERTAIN', 'p_evidence_uncalibrated': '0.8',
             'claim': 'z', 'abstract': 'c'},
            {'claim_id': 'c4', 'doc_id': 'd4', 'gold': 'INSUFFICIENT_EVIDENCE', 'old_selected': 'INSUFFICIENT_EVIDENCE',
             'new_selected': 'INSUFFICIENT_EVIDENCE', 'new_uncertain': 'INSUFFICIENT_EVIDENCE', 'p_evidence_uncalibrated': '0.1',
             'claim': 't', 'abstract': 'd'}
        ]
        self.source = []
        for r in self.rows:
            self.source.append({'claim_id': r['claim_id'], 'doc_id': r['doc_id'], 'gold': r['gold'],
                'source_label_provenance': 'EXPLICIT_EVIDENCE' if r['gold'] in ('SUPPORT', 'REFUTE') else 'CITED_NO_EVIDENCE_ANNOTATION',
                'source_verification': 'YES_MATCHED_UPSTREAM_ARCHIVE'})
        self.summary = {'source_data_verified_with_original_tarball': True, 'n_pairs': 4,
                        'n_explicit_support_refute': 2, 'n_cited_unannotated_NEI': 2}

    def valid(self):
        return validate_inputs(self.rows, self.source, self.summary)

    def test_label_provenance_separated(self):
        rows = self.valid()
        self.assertEqual(rows[0]['semantic_reference_label'], 'SUPPORT')
        self.assertEqual(rows[2]['official_benchmark_label'], 'INSUFFICIENT_EVIDENCE')
        self.assertEqual(rows[2]['semantic_reference_label'], 'NOT_ANNOTATED')
        self.assertEqual(rows[2]['is_semantically_judged'], 'NO')

    def test_unannotated_predictions_are_not_false_positive_counts(self):
        m = score_unannotated(self.valid(), 'new_selected')
        self.assertEqual(m['pred_support_unverified'], 1)
        self.assertEqual(m['n_cited_without_explicit_evidence_annotation'], 2)
        self.assertFalse(any('false_positive' in k.lower() for k in m))

    def test_positive_metrics_only_include_explicit_pairs(self):
        m = score_explicit(self.valid(), 'new_selected')
        self.assertEqual(m['n_explicit_annotated_pairs'], 2)
        self.assertEqual(m['refute_as_support_count'], 0)
        self.assertEqual(m['correct_explicit_pairs'], 1)
        self.assertAlmostEqual(m['all_explicit_accuracy_insufficient_and_uncertain_counted_incorrect'], 0.5)

    def test_official_protocol_still_retained(self):
        m = score_official(self.valid(), 'new_selected')
        self.assertEqual(m['n'], 4)
        self.assertEqual(m['official_protocol_correct'], 2)

    def test_abstention_separate_from_insufficient(self):
        m = score_official(self.valid(), 'new_uncertain')
        self.assertEqual(m['prediction_distribution']['UNCERTAIN'], 2)
        self.assertEqual(m['prediction_distribution']['INSUFFICIENT_EVIDENCE'], 1)
        self.assertAlmostEqual(m['decided_coverage_including_insufficient_as_decision'], 0.5)

    def test_paired_comparison(self):
        m = paired_comparison(self.valid())
        self.assertEqual(m['improved_pairs'], 1)
        self.assertEqual(m['degraded_pairs'], 1)
        self.assertEqual(m['net_improvement'], 0)

    def test_reject_unverified_provenance(self):
        s = dict(self.summary, source_data_verified_with_original_tarball=False)
        with self.assertRaisesRegex(ValueError, 'verification'):
            validate_inputs(self.rows, self.source, s)

    def test_reject_gold_drift(self):
        src = copy.deepcopy(self.source)
        src[0]['gold'] = 'REFUTE'
        with self.assertRaisesRegex(ValueError, 'Gold label mismatch'):
            validate_inputs(self.rows, src, self.summary)

    def test_reject_duplicate_and_missing_pairs(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            validate_inputs(self.rows * 2, self.source, self.summary)
        with self.assertRaisesRegex(ValueError, 'key mismatch'):
            validate_inputs(self.rows[:-1], self.source, self.summary)

    def test_reject_negative_cited_inferred_as_explicit(self):
        src = copy.deepcopy(self.source)
        src[2]['source_label_provenance'] = 'EXPLICIT_EVIDENCE'
        with self.assertRaisesRegex(ValueError, 'Explicit evidence'):
            validate_inputs(self.rows, src, self.summary)

    def test_ai_cannot_replace_gold(self):
        rows = self.valid()
        mapping = [{'case_id': 'C001', 'claim_id': 'c3', 'doc_id': 'd3'}]
        reviews = [{'case_id': 'C001', 'AI_01_label': 'SUPPORT', 'AI_02_label': 'SUPPORT'}]
        joined, summary = attach_ai_diagnostics(rows, mapping, reviews)
        self.assertEqual(joined[0]['semantic_reference_label'], 'NOT_ANNOTATED')
        self.assertEqual(joined[0]['AI_01_label_NOT_GOLD'], 'SUPPORT')
        self.assertEqual(score_unannotated(rows, 'new_selected')['n_cited_without_explicit_evidence_annotation'], 2)
        self.assertEqual(summary['n_ai_diagnostic_pairs'], 1)

    def test_review_queue_unannotated_not_claimed_error(self):
        queue = build_review_queue(self.valid())
        q = next(x for x in queue if x['doc_id'] == 'd3')
        self.assertIn('NOT_AN_ERROR', q['review_priority'])

    def test_end_to_end_writes_reproducible_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_csv(d/'per_pair.csv', list(self.rows[0]), self.rows)
            write_csv(d/'provenance.csv', list(self.source[0]), self.source)
            (d/'summary.json').write_text(json.dumps(self.summary), encoding='utf-8')
            args = SimpleNamespace(per_pair=d/'per_pair.csv', provenance=d/'provenance.csv',
                                   source_summary=d/'summary.json', output=d/'audit',
                                   prepare_only=False, ai_review=None, case_map=None)
            result = run(args)
            self.assertTrue((d/'audit'/'per_pair_epistemic.csv').exists())
            self.assertTrue((d/'audit'/'REPORT.md').exists())
            self.assertEqual(result['total_pairs'], 4)
            self.assertTrue(result['source_verified_with_original_tarball'])

    def test_prepare_only_is_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_csv(d/'per_pair.csv', list(self.rows[0]), self.rows)
            write_csv(d/'provenance.csv', list(self.source[0]), self.source)
            (d/'summary.json').write_text(json.dumps(self.summary), encoding='utf-8')
            args = SimpleNamespace(per_pair=d/'per_pair.csv', provenance=d/'provenance.csv',
                                   source_summary=d/'summary.json', output=d/'must_not_exist',
                                   prepare_only=True, ai_review=None, case_map=None)
            run(args)
            self.assertFalse((d/'must_not_exist').exists())


if __name__ == '__main__':
    unittest.main()
