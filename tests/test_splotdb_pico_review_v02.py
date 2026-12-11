import json, tempfile, unittest, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import splotdb_pico_review_v01 as v01
from splotdb_pico_review_v02 import annotate, audit, sha, jsonl
from splotdb_outcome_linking_v01 import link

TEXT='A trial compared drug and placebo. The mean difference 2 (95% CI 1-3; p=0.01) was reported.'
DUP='Drug or placebo was given; the placebo arm was larger. The mean difference 2 (95% CI 1-3; p=0.01) was reported.'

def build(text,before=()):
    """Candidate + parts for a RESULTS section preceded by optional (label,text) sections."""
    i=len(before); rows=[]
    for raw,kind,parsed in [('mean difference 2','EFFECT_ESTIMATE',{'value':2}),('95% CI 1-3','CONFIDENCE_INTERVAL',{'first_bound':1,'second_bound':3}),('p=0.01','P_VALUE',{'value':.01})]:
        a=text.index(raw);b=a+len(raw)
        rows.append(dict(pmid='123',section='RESULTS',section_index=i,start_in_normalized_section=a,end_in_normalized_section=b,kind=kind,raw=raw,parsed=parsed,context=text,section_sha256=sha(text.encode()),scope='RESULTS_SECTION',flags=[]))
    c=link(rows)[0][0]
    return c,[*before,('RESULTS',text)],rows

def seed(c,**fields): return dict(candidate_id=c['candidate_id'],context_sha256=sha(c['context'].encode()),fields=fields)

class PicoV02Tests(unittest.TestCase):
    # C13: v01 took the first of several occurrences (context.index / text.find) and marked it verified.
    def test_context_duplicate_rejected_naming_candidate(self):
        c,parts,_=build(DUP)
        with self.assertRaises(ValueError) as e:annotate(c,seed(c,comparator={'value':'Placebo','quote':'placebo'}),parts)
        self.assertIn(c['candidate_id'],str(e.exception));self.assertIn('Ambiguous',str(e.exception))
        self.assertEqual(v01.annotate(c,seed(c,comparator={'value':'Placebo','quote':'placebo'}),parts)['field_evidence']['comparator']['start'],DUP.index('placebo')) # old silent first hit
    def test_context_seed_start_selects_occurrence(self):
        c,parts,_=build(DUP);second=DUP.index('placebo arm')
        ev=annotate(c,seed(c,comparator={'value':'Placebo','quote':'placebo','start':second}),parts)['field_evidence']['comparator']
        self.assertEqual((ev['start'],ev['end'],ev['section_index']),(second,second+7,0))
    def test_context_seed_start_checked(self):
        c,parts,_=build(DUP)
        for bad in (DUP.index('placebo')+1,True,-1,'5'):
            self.assertRaises(ValueError,annotate,c,seed(c,comparator={'value':'Placebo','quote':'placebo','start':bad}),parts)
        self.assertRaises(ValueError,annotate,c,seed(c,comparator={'value':'Placebo','quote':'placebo','start':DUP.index('placebo'),'section_index':1}),parts)
    def test_overlapping_occurrences_counted(self):
        c,parts,_=build('Arm AAA got drug. The mean difference 2 (95% CI 1-3; p=0.01) was reported.')
        self.assertRaises(ValueError,annotate,c,seed(c,population={'value':'AA','quote':'AA'}),parts)
    def test_full_abstract_duplicate_within_section_rejected(self):
        c,parts,_=build(TEXT,[('METHODS','Enrolled adults with ALS; adults with ALS were randomised.')])
        s=seed(c,population={'value':'Adults with ALS','quote':'adults with ALS','source':'FULL_ABSTRACT_OPTIONAL'})
        self.assertIsNotNone(v01.annotate(c,s,parts)['population']) # old: one find() per section -> accepted
        self.assertRaises(ValueError,annotate,c,s,parts)
        s=seed(c,population={'value':'Adults with ALS','quote':'with ALS','source':'FULL_ABSTRACT_OPTIONAL'})
        with self.assertRaises(ValueError) as e:annotate(c,s,parts)
        self.assertIn(c['candidate_id'],str(e.exception))
    def test_full_abstract_duplicate_across_sections_rejected(self):
        c,parts,_=build(TEXT,[('METHODS','Drug versus placebo in adults.')])
        s=seed(c,comparator={'value':'Placebo','quote':'placebo','source':'FULL_ABSTRACT_OPTIONAL'})
        self.assertIsNone(v01.annotate(c,s,parts)['comparator']) # old: silently skipped
        self.assertRaises(ValueError,annotate,c,s,parts)
    def test_full_abstract_seed_offset_disambiguates(self):
        c,parts,_=build(TEXT,[('METHODS','Drug versus placebo in adults.')])
        ev=annotate(c,seed(c,comparator={'value':'Placebo','quote':'placebo','source':'FULL_ABSTRACT_OPTIONAL','section_index':1,'start':TEXT.index('placebo')}),parts)['field_evidence']['comparator']
        self.assertEqual((ev['section_index'],ev['section'],ev['start']),(1,'RESULTS',TEXT.index('placebo')))
        self.assertEqual(annotate(c,seed(c,comparator={'value':'Placebo','quote':'placebo','source':'FULL_ABSTRACT_OPTIONAL','section_index':0}),parts)['field_evidence']['comparator']['section'],'METHODS')
        self.assertRaises(ValueError,annotate,c,seed(c,comparator={'value':'Placebo','quote':'placebo','source':'FULL_ABSTRACT_OPTIONAL','start':0}),parts)
        # A pinned offset for a quote absent from the abstract is an error, not a silently null field.
        self.assertRaises(ValueError,annotate,c,seed(c,population={'value':'X','quote':'absent quote','source':'FULL_ABSTRACT_OPTIONAL','start':3}),parts)
    def test_unique_and_missing_unchanged(self):
        c,parts,_=build(TEXT)
        self.assertEqual(annotate(c,seed(c,comparator={'value':'Placebo','quote':'placebo'}),parts),v01.annotate(c,seed(c,comparator={'value':'Placebo','quote':'placebo'}),parts))
        self.assertIsNone(annotate(c,seed(c,population={'value':'X','quote':'not in abstract','source':'FULL_ABSTRACT_OPTIONAL'}),parts)['population'])
        self.assertRaises(ValueError,annotate,c,seed(c,comparator={'value':'X','quote':'missing'}),parts)
    def test_end_to_end_output_format_matches_v01(self):
        c,parts,rows=build(TEXT)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);papers=p/'papers';mentions=p/'mentions';candidates=p/'candidates';summary=p/'summary';seeds=p/'seeds'
            jsonl(papers,[dict(pmid='123',title='Test',abstract=TEXT,abstract_sections=[dict(label='RESULTS',text=TEXT)])]);jsonl(mentions,rows);jsonl(candidates,[c]);jsonl(seeds,[seed(c,comparator={'value':'Placebo','quote':'placebo'})])
            summary.write_text(json.dumps(dict(corpus_sha256_reported=sha(papers.read_bytes()),mentions_sha256=sha(mentions.read_bytes()),estimate_candidates=1,numeric_mentions=3)))
            r1=v01.audit(papers,mentions,candidates,summary,seeds,p/'o1');r2=audit(papers,mentions,candidates,summary,seeds,p/'o2')
            self.assertEqual(r2['version'],'v0.2');self.assertEqual(set(r1),set(r2));self.assertEqual({k:v for k,v in r1.items() if k not in ('version','limitations')},{k:v for k,v in r2.items() if k not in ('version','limitations')})
            for f in ('pico_candidates.jsonl','unlinked_review_queue.jsonl','candidate_source_abstracts.jsonl','pico_review.csv'):self.assertEqual((p/'o1'/f).read_bytes(),(p/'o2'/f).read_bytes(),f)
            self.assertRaises(FileExistsError,audit,papers,mentions,candidates,summary,seeds,p/'o2')
            jsonl(seeds,[seed(c,comparator={'value':'Placebo','quote':'a'})]);self.assertRaises(ValueError,audit,papers,mentions,candidates,summary,seeds,p/'o3')
if __name__=='__main__':unittest.main()
