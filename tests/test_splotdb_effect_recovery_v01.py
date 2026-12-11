import json, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from splotdb_effect_recovery_v01 import recover, audit, section_map, sha, START, END, BARE, EXPLICIT

def paper(text,label='RESULTS'):
    return {'pmid':'123','abstract':text,'abstract_sections':[{'label':label,'text':text}]}
def pending(text,pattern=BARE,label='RESULTS'):
    m=pattern.search(text);a,b=m.span('praw')
    return {'pmid':'123','section_index':0,'section':label,'section_sha256':sha(text.encode()),START:a,END:b,'raw':text[a:b],'kind':'P_VALUE'}

class RecoveryTests(unittest.TestCase):
    def test_bare_measure_and_interval_unknown(self):
        t='Adjusted analysis (0·32 [0·14-0·73], p=0·007).';r=recover([paper(t)],[],[pending(t)])[0]
        self.assertEqual((r['estimate'],r['p_value']),(.32,.007));self.assertIsNone(r['measure_as_written']);self.assertIsNone(r['interval_level_percent'])
    def test_explicit_abbreviation(self):
        t='Treatment effect (HR 0.28, 95% CI 0.12-0.63; p = 0.002).';r=recover([paper(t)],[],[pending(t,EXPLICIT)])[0]
        self.assertEqual((r['measure_as_written'],r['interval_level_percent']),('HR',95.0))
    def test_unlinked_p_required(self):
        self.assertEqual(recover([paper('(0.32 [0.14-0.73], p=0.007)')],[],[]),[])
    def test_no_background(self):
        t='Earlier trial (0.32 [0.14-0.73], p=0.007).';self.assertEqual(recover([paper(t,'BACKGROUND')],[],[pending(t,label='BACKGROUND')]),[])
    def test_reversed_bounds_flagged(self):
        t='(0.32 [0.73-0.14], p=0.007)';self.assertIn('ESTIMATE_OUTSIDE_INTERVAL_OR_REVERSED_BOUNDS',recover([paper(t)],[],[pending(t)])[0]['flags'])
    def test_wrong_source_rejected(self):
        t='(0.32 [0.14-0.73], p=0.007)';r=pending(t);r['raw']='p=0.008'
        with self.assertRaises(ValueError):recover([paper(t)],[],[r])
    def test_duplicate_queue_rejected(self):
        t='(0.32 [0.14-0.73], p=0.007)';r=pending(t)
        with self.assertRaises(ValueError):recover([paper(t)],[],[r,r])
    def test_invalid_p(self):
        t='(0.32 [0.14-0.73], p=1.7)';self.assertEqual(recover([paper(t)],[],[pending(t)]),[])
    def test_interaction_not_inferred(self):
        t='Interaction (1·0003 [1·0001-1·0005], p=0·001).';r=recover([paper(t)],[],[pending(t)])[0]
        self.assertIsNone(r['analysis_role']);self.assertIsNone(r['outcome'])
    def test_audit_and_no_overwrite(self):
        t='(0.32 [0.14-0.73], p=0.007)'
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);p=d/'papers.jsonl';p.write_text(json.dumps(paper(t))+'\n');q=d/'pico';q.mkdir();(q/'pico_candidates.jsonl').write_text('');(q/'unlinked_review_queue.jsonl').write_text(json.dumps(pending(t))+'\n');s=d/'summary.json';s.write_text(json.dumps({'corpus_sha256_reported':sha(p.read_bytes()),'estimate_candidates':0,'unlinked_statistics':{'P_VALUE':1}}));out=d/'out'
            r=audit(p,q,s,out);self.assertEqual(r['recovered_candidates'],1);self.assertEqual(r['original_unlinked_preserved'],1)
            with self.assertRaises(FileExistsError):audit(p,q,s,out)
    def test_no_ordinary_or(self):
        self.assertIsNone(EXPLICIT.search('or 0.28, 95% CI 0.12-0.63; p = 0.002'))
if __name__=='__main__':unittest.main()
