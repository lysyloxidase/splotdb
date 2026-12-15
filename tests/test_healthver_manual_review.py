import csv
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('healthver_summary', ROOT / 'benchmarks/summarize_healthver_manual_review.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class HealthVerReviewTests(unittest.TestCase):
    def setUp(self):
        self.sample = [
            dict(claim_id='1',doc_id='2',gold='REFUTE',review_group='A',stage_error='FN',old_selected='INSUFFICIENT_EVIDENCE',new_selected='INSUFFICIENT_EVIDENCE'),
            dict(claim_id='3',doc_id='4',gold='SUPPORT',review_group='B',stage_error='WRONG',old_selected='REFUTE',new_selected='SUPPORT'),
        ]

    def test_complete_review(self):
        labels = [dict(row_key='1::2',human_label='REFUTE',evidence_sufficient='yes',annotation_questionable='no')]
        summary, joined=mod.aggregate(self.sample,labels)
        self.assertEqual(summary['overall']['completed'],1)
        self.assertEqual(summary['overall']['label_matches_gold'],1)
        self.assertEqual(summary['overall']['label_concordance_among_resolved'],1)
        self.assertEqual(len(joined),2)

    def test_unresolved_not_denominator(self):
        labels = [dict(row_key='1::2',human_label='UNDETERMINABLE',evidence_sufficient='unclear')]
        summary,_ = mod.aggregate(self.sample,labels)
        self.assertEqual(summary['overall']['completed'],1)
        self.assertIsNone(summary['overall']['label_concordance_among_resolved'])

    def test_partial_not_completed(self):
        labels=[dict(row_key='1::2',human_label='REFUTE',evidence_sufficient='')]
        summary,_=mod.aggregate(self.sample,labels)
        self.assertEqual(summary['overall']['completed'],0)

    def test_disagreement(self):
        labels=[dict(row_key='1::2',human_label='SUPPORT',evidence_sufficient='yes')]
        summary,_=mod.aggregate(self.sample,labels)
        self.assertEqual(summary['overall']['label_disagrees_gold'],1)

    def test_unknown_pair_rejected(self):
        with self.assertRaises(ValueError):
            mod.aggregate(self.sample,[dict(row_key='999::2',human_label='REFUTE',evidence_sufficient='yes')])

    def test_duplicate_pair_rejected(self):
        with self.assertRaises(ValueError):
            mod.aggregate(self.sample,[dict(row_key='1::2'),dict(row_key='1::2')])

    def test_unknown_label_rejected(self):
        with self.assertRaises(ValueError):
            mod.aggregate(self.sample,[dict(row_key='1::2',human_label='YES',evidence_sufficient='yes')])

    @unittest.skipUnless((ROOT / 'data/healthver_manual_review_60.csv').is_file(), 'HealthVer review data is not distributed with the code')
    def test_source_is_sixty_full_abstracts(self):
        rows=mod.read_csv(ROOT / 'data/healthver_manual_review_60.csv')
        self.assertEqual(len(rows),60)
        self.assertEqual(len({(r['claim_id'],r['doc_id']) for r in rows}),60)
        self.assertTrue(all(len(r['abstract'])>=250 for r in rows))
        from collections import Counter
        self.assertEqual(sorted(Counter(r['review_group'] for r in rows).values()),[15,15,15,15])

    @unittest.skipUnless((ROOT / 'tools/healthver_manual_review_60.html').is_file(), 'built review page embeds HealthVer data and is not distributed')
    def test_browser_review_file_contains_all_cases(self):
        s=(ROOT/'tools/healthver_manual_review_60.html').read_text(encoding='utf-8')
        self.assertTrue(s.startswith('<!doctype html>'))
        self.assertIn('const ITEMS = [',s)
        self.assertNotIn('__JSON_DATA__',s)
        self.assertIn("type:'text/csv",s)  # the page offers a CSV export (its button label is not checked)
        self.assertIn('localStorage',s)


if __name__ == '__main__':
    unittest.main()
