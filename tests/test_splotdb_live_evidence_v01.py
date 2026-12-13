"""Fast offline tests. No GPU/transformer downloads or writes to SplotDB."""
import importlib.util
import json
import pathlib
import sys
import types
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
PATH = ROOT/'tools'/'splotdb_live_evidence_v01.py'
spec=importlib.util.spec_from_file_location('splotdb_live_evidence_v01',PATH)
mod=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=mod
spec.loader.exec_module(mod)


class TestValidation(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(mod.validate_claim('  COVID-19 vaccine efficacy  '),'COVID-19 vaccine efficacy')
    def test_empty(self):
        with self.assertRaises(ValueError): mod.validate_claim('')
    def test_short(self):
        with self.assertRaises(ValueError): mod.validate_claim('abc')
    def test_long(self):
        with self.assertRaises(ValueError): mod.validate_claim('a'*1201)
    def test_wrong_type(self):
        with self.assertRaises(ValueError): mod.validate_claim({'a':1})
    def test_control(self):
        with self.assertRaises(ValueError): mod.validate_claim('abcdef\0hijk')

class TestPrediction(unittest.TestCase):
    def test_no_evidence_not_refute(self):
        self.assertEqual(mod.choose_prediction(.2,[.8,.1,.1])['prediction'],'INSUFFICIENT_EVIDENCE')
    def test_support(self):
        self.assertEqual(mod.choose_prediction(.9,[.1,.8,.1])['prediction'],'SUPPORT')
    def test_refute(self):
        self.assertEqual(mod.choose_prediction(.9,[.8,.1,.1])['prediction'],'REFUTE')
    def test_neutral_abstains(self):
        r=mod.choose_prediction(.9,[.12,.11,.77])
        self.assertEqual(r['prediction'],'UNCERTAIN')
        self.assertEqual(r['historical_forced_prediction'],'REFUTE')
    def test_prob_nonfinite(self):
        with self.assertRaises(ValueError): mod.choose_prediction(float('nan'),[.1,.1,.8])
    def test_out_of_range(self):
        with self.assertRaises(ValueError): mod.choose_prediction(.7,[1.2,-.2,0])

class TestRecords(unittest.TestCase):
    def setUp(self):
        self.d={'doc_id':'123','rank':2,'title':'Test title','premise':'Alpha. Beta. Gamma.',
                'abstract_sentences':['Alpha.','Beta.','Gamma.']}
    def test_unknown_truth(self):
        r=mod.result_record(self.d,.9,[.1,.85,.05],[0,2],.5)
        self.assertEqual(r['reference_label'],'NOT_ANNOTATED')
        self.assertTrue(r['model_prediction_only'])
        self.assertEqual(r['selected_text'],'Alpha. Gamma.')
        self.assertNotIn('gold',r)
    def test_prediction_not_truth(self):
        r=mod.result_record(self.d,.9,[.1,.85,.05],[1],.5)
        self.assertEqual(r['prediction'],'SUPPORT')
        self.assertEqual(r['source_annotation_status'],'NOT_ANNOTATED_FOR_AD_HOC_QUERY')

class TestOfflineEngine(unittest.TestCase):
    def test_query_uses_real_helpers_with_mocked_models(self):
        class Embedder:
            def encode(self,*args,**kwargs):
                class V:
                    def tolist(self):return [1.0,0.0]
                return [V()]
        class DB:
            seen={}
            def search_approx(self,*args,**kwargs):
                DB.seen.update(kwargs)
                return [{'id':'1','text':'Alpha and Beta'}]
            def search_keyword(self,*args,**kwargs):
                return [{'id':'1','text':'Alpha and Beta'}]
        engine=mod.EvidenceEngine.__new__(mod.EvidenceEngine)
        engine.args=types.SimpleNamespace(pool=50,ef_search=128,rerank_budget=40,top_docs=5,
                                           sentences=3,batch_size=8,max_length=256,threshold=.5)
        engine.embedder=Embedder()
        engine.space='sentence-transformers/all-MiniLM-L6-v2#dim=2;norm=l2'
        engine.db=DB()
        engine.med=engine.medtok=engine.torch=engine.det=engine.dettok=engine.stance=engine.stancetok=object()
        engine.device='cpu'
        engine.corpus={'1':{'doc_id':1,'title':'Alpha paper','abstract':['Alpha sentence.','Beta sentence.']}}
        with patch.object(mod,'score_med',return_value=[3.2]),patch.object(mod,'score_nli',side_effect=[
            [[.1,.8,.1]], # detector for full abstract
            [[.1,.7,.2],[.1,.7,.2]], # sentence scoring
            [[.1,.7,.2]], # selected snippet
        ]):
            result=engine.query('Alpha is associated with beta.')
        self.assertEqual(len(result['results']),1)
        self.assertEqual(result['results'][0]['prediction'],'SUPPORT')
        self.assertEqual(result['results'][0]['reference_label'],'NOT_ANNOTATED')
        self.assertEqual(result['claim_truth_status'],'NOT_ESTABLISHED')
        self.assertEqual(DB.seen['embedding_space'],engine.space)  # query vectors are checked against the index space
        json.dumps(result,allow_nan=False)

if __name__=='__main__':unittest.main()
