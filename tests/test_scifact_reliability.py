import importlib.util
import unittest
from pathlib import Path

src = Path(__file__).resolve().parents[1] / 'benchmarks' / 'scifact_reliability_audit.py'
spec = importlib.util.spec_from_file_location('reliability',src)
r = importlib.util.module_from_spec(spec)
import sys
sys.modules[spec.name]=r
spec.loader.exec_module(r)


def row(gold, ev, s, f, claim='1', doc='2'):
    return {'claim_id':claim,'doc_id':doc,'gold':gold,'pred_two_stage':'SUPPORT',
            'p_evidence_uncalibrated':str(ev),'p_support_stance_uncalibrated':str(s),
            'p_refute_stance_uncalibrated':str(f)}


class ReliabilityTests(unittest.TestCase):
    def test_baseline_decision(self):
        a=r.PROFILES[0]
        self.assertEqual(r.decision(row(r.SUPPORT,.8,.3,.2),a),r.SUPPORT)
        self.assertEqual(r.decision(row(r.REFUTE,.8,.2,.3),a),r.REFUTE)
        self.assertEqual(r.decision(row(r.NEI,.2,.3,.2),a),r.NEI)

    def test_strict_abstains(self):
        a=r.PROFILES[2]
        self.assertEqual(r.decision(row(r.SUPPORT,.8,.8,.1),a),r.UNCERTAIN)
        self.assertEqual(r.decision(row(r.SUPPORT,.99,.4,.3),a),r.UNCERTAIN)
        self.assertEqual(r.decision(row(r.REFUTE,.99,.01,.95),a),r.REFUTE)

    def test_gold_does_not_affect_decision(self):
        a=r.PROFILES[1]
        self.assertEqual(r.decision(row(r.UNJUDGED,.99,.89,.09),a),
                         r.decision(row(r.REFUTE,.99,.89,.09),a))

    def test_unjudged_is_excluded_from_precision(self):
        inputs=[row(r.SUPPORT,.9,.8,.1,'1','1'),row(r.REFUTE,.9,.8,.1,'2','1'),
                row(r.UNJUDGED,.9,.8,.1,'3','1')]
        pred=[r.SUPPORT]*3
        s=r.summary_of(inputs,pred,{'1','2'})
        self.assertEqual(s['judged_pairs'],2)
        self.assertEqual(s['wrong_support_on_judged'],1)
        self.assertEqual(s['unjudged_support_predictions__UNKNOWN_CORRECTNESS'],1)
        self.assertEqual(s['support_precision_judged'],.5)
        self.assertEqual(s['annotated_positive_claim_success_count'],1)

    def test_empty_decisive_is_not_perfect_precision(self):
        inputs=[row(r.SUPPORT,.2,.8,.1),row(r.UNJUDGED,.2,.8,.1,'2','2')]
        s=r.summary_of(inputs,[r.UNCERTAIN,r.UNCERTAIN])
        self.assertIsNone(s['support_precision_judged'])
        self.assertIsNone(s['decisive_accuracy_among_judged_decisions'])

    def test_claim_conflicts(self):
        inputs=[row(r.SUPPORT,.9,.8,.1,'1','1'),row(r.REFUTE,.9,.1,.8,'1','2')]
        s=r.summary_of(inputs,[r.SUPPORT,r.REFUTE])
        self.assertEqual(s['claims_with_both_support_and_refute_predictions'],1)

    def test_invalid_probability_rejected(self):
        with self.assertRaises(ValueError):
            r.decision(row(r.SUPPORT,float('nan'),.9,.1),r.PROFILES[0])

    def test_review_priority(self):
        self.assertTrue(r.priority(row(r.REFUTE,.8,.9,.1),r.SUPPORT,r.UNCERTAIN).startswith('P0'))
        self.assertTrue(r.priority(row(r.UNJUDGED,.8,.9,.1),r.SUPPORT,r.UNCERTAIN).startswith('P2'))


if __name__=='__main__':
    unittest.main()
