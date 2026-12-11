import importlib.util
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'benchmarks'))
from healthver_independent_common import (
    read_healthver_archive, prepare_pairs, choose_sentences,
    two_stage,new_stage,classification_metrics,exact_mcnemar,normalize_label)


class HealthVerIndependentTests(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(normalize_label('CONTRADICT'),'REFUTE')
        self.assertEqual(normalize_label('NEI'),'INSUFFICIENT_EVIDENCE')
        self.assertRaises(ValueError,normalize_label,'UNJUDGED')

    def test_pairs_keep_known_nei_only(self):
        claims=[{'id':7,'claim':'Example','doc_ids':[2,3],
                 'evidence':{'2':[{'label':'CONTRADICT','sentences':[0]}]}}]
        corpus=[{'doc_id':2,'title':'X','abstract':['No effect.']},
                {'doc_id':3,'title':'Y','abstract':['Unrelated.']}]
        r,g=prepare_pairs(claims,corpus)
        self.assertEqual(len(r),2)
        self.assertEqual(g,['REFUTE','INSUFFICIENT_EVIDENCE'])
        self.assertEqual(r[0]['abstract'],'No effect.')

    def test_conflicting_gold_fails(self):
        claims=[{'id':1,'claim':'x','doc_ids':[2], 'evidence':{'2':[
            {'label':'SUPPORT'}, {'label':'CONTRADICT'}]}}]
        corpus=[{'doc_id':2,'abstract':['x']}]
        self.assertRaises(ValueError,prepare_pairs,claims,corpus)

    def test_document_missing_fails(self):
        claims=[{'id':1,'claim':'x','doc_ids':[2], 'evidence':{}}]
        self.assertRaises(ValueError,prepare_pairs,claims,[])

    def test_selection_preserves_original_order(self):
        score=[[.2,.2,.6],[.4,.3,.3],[.1,.8,.1],[.7,.05,.25]]
        self.assertEqual(choose_sentences(score,2),[2,3])

    def test_detector_and_stance(self):
        self.assertEqual(two_stage(.1,[.1,.85,.05]),'INSUFFICIENT_EVIDENCE')
        self.assertEqual(two_stage(.8,[.75,.2,.05]),'REFUTE')
        self.assertEqual(new_stage(.8,[.52,.48],confidence=.8),'UNCERTAIN')
        self.assertEqual(new_stage(.8,[.10,.90],confidence=.8),'SUPPORT')

    def test_metrics_including_abstention(self):
        g=['SUPPORT','REFUTE','INSUFFICIENT_EVIDENCE']
        p=['SUPPORT','UNCERTAIN','SUPPORT']
        m=classification_metrics(g,p)
        self.assertEqual(m['false_support'],1)
        self.assertEqual(m['refute_as_support'],0)
        self.assertEqual(m['coverage'],2/3)
        self.assertEqual(m['accuracy_all_with_uncertain_counted_wrong'],1/3)

    def test_mcnemar_exact(self):
        g=['SUPPORT']*5
        old=['REFUTE']*5
        new=['SUPPORT']*5
        m=exact_mcnemar(g,old,new)
        self.assertEqual(m['old_wrong_new_correct'],5)
        self.assertEqual(m['p_exact_two_sided'],.0625)

    def test_tarfile_no_extraction(self):
        with tempfile.TemporaryDirectory() as temp:
            file=Path(temp)/'data.tar.gz'
            with tarfile.open(file,'w:gz') as tar:
                for key,content in {
                    'data/healthver/corpus.jsonl': [{'doc_id':2,'title':'x','abstract':['x']}],
                    'data/healthver/claims_test.jsonl': [{'id':1,'claim':'x','doc_ids':[2],'evidence':{}}]
                }.items():
                    payload=''.join(json.dumps(obj)+'\n' for obj in content).encode()
                    info=tarfile.TarInfo(key);info.size=len(payload)
                    tar.addfile(info,io.BytesIO(payload))
            claims,corpus=read_healthver_archive(file)
            self.assertEqual(len(claims),1)
            self.assertEqual(len(corpus),1)

if __name__=='__main__': unittest.main()
