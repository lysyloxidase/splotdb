import json, tempfile, unittest, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from splotdb_pico_review_v01 import annotate, audit, sha, jsonl
from splotdb_outcome_linking_v01 import link

class PicoTests(unittest.TestCase):
    def setUp(self):
        self.text='A trial compared drug and placebo. The mean difference 2 (95% CI 1-3; p=0.01) was reported.'
        self.parts=[('RESULTS',self.text)]
        self.rows=[]
        for raw,kind,parsed in [('mean difference 2','EFFECT_ESTIMATE',{'value':2}),('95% CI 1-3','CONFIDENCE_INTERVAL',{'first_bound':1,'second_bound':3}),('p=0.01','P_VALUE',{'value':.01})]:
            a=self.text.index(raw);b=a+len(raw)
            self.rows.append(dict(pmid='123',section='RESULTS',section_index=0,start_in_normalized_section=a,end_in_normalized_section=b,kind=kind,raw=raw,parsed=parsed,context=self.text,section_sha256=sha(self.text.encode()),scope='RESULTS_SECTION',flags=[]))
        self.c=link(self.rows)[0][0]
        self.seed=dict(candidate_id=self.c['candidate_id'],context_sha256=sha(self.c['context'].encode()),fields={'comparator':{'value':'Placebo','quote':'placebo'}})
    def test_exact_quote(self):
        r=annotate(self.c,self.seed,self.parts);self.assertEqual(r['comparator'],'Placebo');self.assertEqual(r['pico_status'],'NOT_VERIFIED');self.assertEqual(r['field_evidence']['comparator']['start'],self.text.index('placebo'))
    def test_quote_missing(self):
        self.seed['fields']['comparator']['quote']='missing';self.assertRaises(ValueError,annotate,self.c,self.seed,self.parts)
    def test_context_hash_mismatch(self):
        self.seed['context_sha256']='bad';self.assertRaises(ValueError,annotate,self.c,self.seed,self.parts)
    def test_missing_optional(self):
        self.seed['fields']['population']={'value':'Unknown','quote':'not in abstract','source':'FULL_ABSTRACT_OPTIONAL'};self.assertIsNone(annotate(self.c,self.seed,self.parts)['population'])
    def test_no_seed(self):self.assertEqual(annotate(self.c,None,self.parts)['seed_status'],'UNREVIEWED')
    def test_quote_source_mismatch(self):self.assertRaises(ValueError,annotate,self.c,self.seed,[('RESULTS',self.text.replace('placebo','control'))])
    def test_end_to_end_and_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);papers=p/'papers';mentions=p/'mentions';candidates=p/'candidates';summary=p/'summary';seeds=p/'seeds';out=p/'out'
            jsonl(papers,[dict(pmid='123',title='Test',abstract=self.text,abstract_sections=[dict(label='RESULTS',text=self.text)])]);jsonl(mentions,self.rows);jsonl(candidates,[self.c]);jsonl(seeds,[self.seed]);summary.write_text(json.dumps(dict(corpus_sha256_reported=sha(papers.read_bytes()),mentions_sha256=sha(mentions.read_bytes()),estimate_candidates=1,numeric_mentions=3)))
            r=audit(papers,mentions,candidates,summary,seeds,out);self.assertEqual(r['pico_independently_verified'],0);self.assertEqual(r['ai_seeded_candidates'],1);self.assertRaises(FileExistsError,audit,papers,mentions,candidates,summary,seeds,out)
            papers.write_text(papers.read_text()+'\n');self.assertRaises(ValueError,audit,papers,mentions,candidates,summary,seeds,p/'other')
if __name__=='__main__':unittest.main()
