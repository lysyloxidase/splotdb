import unittest
from contextlib import redirect_stdout
import io
import tempfile
from unittest.mock import patch
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
from build_healthver_blind_audit_v02 import sample_cases, validate, make_html
from summarize_healthver_blind_audit_v02 import summarize_blind, cohen_kappa, metrics, main as summarize_main

class BlindAuditTests(unittest.TestCase):
    def fixture(self):
        rows=[];pro=[]
        for label in ['REFUTE','SUPPORT','INSUFFICIENT_EVIDENCE']:
            for i in range(5):
                r={'claim_id':f'{label}_{i}','doc_id':'1','gold':label,'claim':'claim','title':'title','abstract':'Full abstract'}
                rows.append(r)
                pro.append({'claim_id':r['claim_id'],'doc_id':'1','gold':label,
                            'source_label_provenance':'CITED_NO_EVIDENCE_ANNOTATION' if label=='INSUFFICIENT_EVIDENCE' else 'EXPLICIT_EVIDENCE',
                            'source_verification':'YES_MATCHED_UPSTREAM_ARCHIVE'})
        return rows,pro
    def test_sampling_claim_distinct_and_balanced(self):
        rows,_=self.fixture(); c=sample_cases(rows,3,42)
        self.assertEqual(len(c),9)
        self.assertEqual(len({x['claim_id'] for x in c}),9)
        self.assertEqual([x['gold'] for x in c].count('REFUTE'),3)
    def test_sampling_deterministic(self):
        r,_=self.fixture();self.assertEqual(sample_cases(r,3,23),sample_cases(r,3,23))
    def test_sampling_insufficient_claims(self):
        r,_=self.fixture()
        with self.assertRaises(ValueError):sample_cases(r,6,23)
    def test_validate_verified_provenance(self):
        r,p=self.fixture(); self.assertEqual(len(validate(r,p)),15)
    def test_validate_reject_unverified(self):
        r,p=self.fixture();p[0]['source_verification']='NO'
        with self.assertRaises(ValueError):validate(r,p)
    def test_validate_reject_mismatch(self):
        r,p=self.fixture();p[0]['gold']='SUPPORT'
        with self.assertRaises(ValueError):validate(r,p)
    def test_html_only_blind_source(self):
        s=make_html([{'case_id':'C1','claim':'test','title':'Some journal','abstract':'ABCDE'}])
        self.assertIn('ABCDE',s)
        self.assertNotIn('old_selected',s)
        self.assertNotIn('benchmark_gold',s)
    def test_agreement(self):
        b=[{'case_id':'1','claim':'a','title':'b','abstract':'x'},{'case_id':'2','claim':'a','title':'b','abstract':'x'}]
        r1={'1':{'label':'SUPPORT'},'2':{'label':'REFUTE'}};r2={'1':{'label':'SUPPORT'},'2':{'label':'SUPPORT'}}
        rows,summary=summarize_blind(b,r1,r2)
        self.assertEqual(summary['agreement_count'],1)
        self.assertEqual(summary['disagreement_count'],1)
        self.assertEqual(len(rows),2)
    def test_kappa(self):
        self.assertEqual(cohen_kappa([('REFUTE','REFUTE'),('SUPPORT','SUPPORT')]),1.0)
    def test_kappa_undefined_when_all_labels_are_the_same(self):
        self.assertIsNone(cohen_kappa([('SUPPORT', 'SUPPORT')] * 3))
    def test_reveal_preserves_completed_adjudication_template(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root/'blind_pairs.csv').write_text('case_id,claim,title,abstract\nC1,claim,title,abstract\n')
            (root/'reviewer1.csv').write_text('case_id,label\nC1,SUPPORT\n')
            (root/'reviewer2.csv').write_text('case_id,label\nC1,REFUTE\n')
            (root/'case_map_PRIVATE.csv').write_text(
                'case_id,gold,source_label_provenance,old_selected,new_selected,new_uncertain\n'
                'C1,SUPPORT,EXPLICIT_EVIDENCE,SUPPORT,REFUTE,UNCERTAIN\n')
            template = root/'adjudication_template.csv'
            template.write_text('case_id,final_label,adjudicator_notes\nC1,SUPPORT,Human work\n')
            before = template.read_bytes()
            args = ['summarize', '--run-dir', str(root), '--reviewer1', str(root/'reviewer1.csv'),
                    '--reviewer2', str(root/'reviewer2.csv'), '--adjudication', str(template), '--reveal']
            with patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()):
                summarize_main()
            self.assertEqual(template.read_bytes(), before)
            self.assertTrue((root/'post_adjudication_scores_PRIVATE.json').exists())
    def test_metrics(self):
        m=metrics(['SUPPORT','REFUTE','REFUTE'],['SUPPORT','REFUTE','SUPPORT'])
        self.assertEqual(m['refute_as_support'],1)
        self.assertAlmostEqual(m['refute_recall'],.5)
        self.assertAlmostEqual(m['support_precision'],.5)
if __name__=='__main__':unittest.main()
