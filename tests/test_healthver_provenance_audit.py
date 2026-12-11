import csv
import importlib.util
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('audit',HERE/'benchmarks'/'healthver_provenance_audit.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

class TestProvenance(unittest.TestCase):
    def setUp(self):
        self.rows=[
            {'claim_id':'1','doc_id':'10','gold':'SUPPORT','old_selected':'SUPPORT','new_selected':'SUPPORT','new_uncertain':'SUPPORT','p_evidence_uncalibrated':'0.9'},
            {'claim_id':'1','doc_id':'11','gold':'INSUFFICIENT_EVIDENCE','old_selected':'SUPPORT','new_selected':'INSUFFICIENT_EVIDENCE','new_uncertain':'INSUFFICIENT_EVIDENCE','p_evidence_uncalibrated':'0.1'},
            {'claim_id':'2','doc_id':'12','gold':'REFUTE','old_selected':'SUPPORT','new_selected':'REFUTE','new_uncertain':'UNCERTAIN','p_evidence_uncalibrated':'0.9'},
        ]
    def test_labels(self):
        self.assertEqual(a.normalize('CONTRADICT'),'REFUTE')
        self.assertEqual(a.normalize('NEI'),'INSUFFICIENT_EVIDENCE')
    def test_validate_duplicate(self):
        a.validate_predictions(self.rows)
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            a.validate_predictions(self.rows+[self.rows[0]])
    def test_infer_provenance_explicit_vs_cited(self):
        ann=a.annotate_provenance(self.rows)
        self.assertEqual([r['source_label_provenance'] for r in ann],
                         ['EXPLICIT_EVIDENCE','CITED_NO_EVIDENCE_ANNOTATION','EXPLICIT_EVIDENCE'])
        self.assertTrue(all(r['source_verification'].startswith('NO_') for r in ann))
    def test_metrics_negative_provenance(self):
        ann=a.annotate_provenance(self.rows)
        x=a.metrics(ann,'old_selected')
        self.assertEqual(x['refute_as_support_count'],1)
        self.assertEqual(x['cited_unannotated_pred_support_count'],1)
        positives=[r for r in ann if r['source_label_provenance']=='EXPLICIT_EVIDENCE']
        self.assertEqual(a.metrics(positives,'new_selected')['accuracy_all'],1.0)
    def test_bootstrap(self):
        pos=[r for r in a.annotate_provenance(self.rows) if r['gold']!='INSUFFICIENT_EVIDENCE']
        res=a.cluster_bootstrap_delta(pos,'old_selected','new_selected','accuracy_all',200)
        self.assertEqual(res['delta_new_minus_old'],.5)
        self.assertEqual(res['unique_claims'],2)
    def test_source_validation(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'data.tar.gz'
            raw=''.join(json.dumps(x)+'\n' for x in [
                {'id':1,'doc_ids':[10,11],'evidence':{'10':[{'label':'SUPPORT','sentences':[0]}]}},
                {'id':2,'doc_ids':[12],'evidence':{'12':[{'label':'CONTRADICT','sentences':[1]}]}}
            ]).encode('utf-8')
            with tarfile.open(path,'w:gz') as tf:
                member=tarfile.TarInfo(name='data/healthver/claims_test.jsonl')
                member.size=len(raw);tf.addfile(member,io.BytesIO(raw))
            m=a.load_archive_source_labels(path)
            self.assertEqual(len(m),3)
            self.assertEqual(m[('1','11')][1],'CITED_NO_EVIDENCE_ANNOTATION')
            a.annotate_provenance(self.rows,m)
            bad=[dict(r) for r in self.rows];bad[0]['gold']='REFUTE'
            with self.assertRaisesRegex(ValueError,'Gold mismatch'):a.annotate_provenance(bad,m)
    def test_manual_review_is_not_gold(self):
        ann=a.annotate_provenance(self.rows)
        queue=a.generate_review_queue(ann,[{'claim_id':'1','doc_id':'10','human_label':'REFUTE','review_notes':'x'}])
        self.assertEqual(queue[0]['benchmark_gold'],'SUPPORT')
        self.assertTrue(queue[0]['AI_only_not_gold'])
        self.assertTrue(queue[0]['disagreement'])

if __name__=='__main__':unittest.main()
