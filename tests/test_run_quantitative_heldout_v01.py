import sys, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'));sys.path.insert(0,str(ROOT/'tests'))
import splotdb_pubmed_heldout_v01 as h
import run_quantitative_heldout_v01 as r
import splotdb_quantitative_evidence_v03 as q
from test_splotdb_pubmed_heldout_v01 import FakeNCBI, DEV

QUOTAS=dict(recall_quotas={'FLAGGED':1,'CLINICAL_UNFLAGGED':1,'UNKNOWN_UNFLAGGED':1,'OTHER_UNFLAGGED':1},calibration=0,srs_quotas={'P_VALUE':2,'COUNT':2})

class Tests(unittest.TestCase):
    def setUp(self):
        self.d=tempfile.TemporaryDirectory();d=self.dir=Path(self.d.name)
        rows=[{'pmid':p,'title':f'Study {p}','abstract':f'RESULTS: HR 0.5 (95% CI 0.3-0.8; p=0.01) in {p} patients.','search_query':q_,'doi':'','publication_year':2020,
               'abstract_sections':[{'label':'RESULTS','text':f'HR 0.5 (95% CI 0.3-0.8; p=0.01) in {p} patients.'}]} for p,q_ in DEV]
        self.dev=d/'dev.jsonl';self.dev.write_text(''.join(json.dumps(x)+'\n' for x in rows))
        q.audit(self.dev,d/'devrun',created_utc='T')
        h.run(self.dev,d/'held',h.AnonymousNCBIClient(opener=FakeNCBI(),sleep=lambda s:None),pool=100,query_scale={},now='T')
        self.sha=h.sha(self.dev.read_bytes())
        for name,value in (('DEV_CORPUS',self.dev),('DEV_CORPUS_SHA256',self.sha)):
            p=patch.object(r.builder,name,value);p.start();self.addCleanup(p.stop)
    def tearDown(self):self.d.cleanup()
    def go(self,**kw):
        d=self.dir;return r.run(d/'held',self.dev,d/'devrun',d/'eval',d/'packet.jsonl',d/'page.html',expected_dev_sha=self.sha,quotas=QUOTAS,created_utc='T',**kw)
    def test_chain(self):
        rep=self.go()
        self.assertEqual(rep['packet']['in_sample'],'NONE');self.assertTrue((self.dir/'eval'/'heldout_report.json').is_file())
        cue=rep['diagnostics']['cue_rejection'];self.assertIn('EFFECT',cue['heldout']);self.assertIn('development',cue)
        st=rep['diagnostics']['standardised_mention_rates'];self.assertIn('P_VALUE',st['rates'])
        with self.assertRaises(FileExistsError):self.go()
    def test_refuses_tampered_snapshot_and_other_extractor(self):
        p=self.dir/'held'/'papers.jsonl';p.write_text(p.read_text()+'\n')
        with self.assertRaisesRegex(ValueError,'does not match its manifest'):self.go()
        p.write_text(p.read_text()[:-1])
        with patch.object(r.builder,'FROZEN_EXTRACTOR',{'sha256':'0'*64,'dependencies':{}}),self.assertRaisesRegex(ValueError,'frozen'):self.go()
        with self.assertRaisesRegex(ValueError,'frozen development corpus'):
            r.run(self.dir/'held',self.dev,self.dir/'devrun',self.dir/'e2',self.dir/'p2.jsonl',self.dir/'p2.html',expected_dev_sha='0'*64,quotas=QUOTAS)
if __name__=='__main__':unittest.main()
