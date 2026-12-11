import sys,unittest,hashlib,json,tempfile
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import splotdb_outcome_linking_v01 as v01
from splotdb_outcome_linking_v02 import link,verify_sections,audit

def rows(text,items,parsed=None):
    result=[];pos=0;parsed=parsed or {}
    for kind,raw in items:
        a=text.index(raw,pos);b=a+len(raw);pos=b
        result.append(dict(pmid='1',section='RESULTS',section_index=0,start_in_normalized_section=a,end_in_normalized_section=b,kind=kind,raw=raw,parsed=dict(parsed.get(raw,{})),flags=[],context=text[max(0,a-220):b+220],section_sha256=hashlib.sha256(text.encode()).hexdigest(),scope='RESULTS_SECTION'))
    return result
HR='HR 0.70, 95% CI 0.80-0.95, p=0.01'
HR_ITEMS=[('EFFECT_ESTIMATE','HR 0.70'),('CONFIDENCE_INTERVAL','95% CI 0.80-0.95'),('P_VALUE','p=0.01')]
NEW=('estimate_validity','anchor_kind','interval_type')
class V01Behaviour(unittest.TestCase):
    """v0.1 linking for v0.2 mention files: same candidates and unlinked rows, plus the new fields."""
    def same(self,r):
        c1,u1=v01.link(r);c2,u2=link(r)
        self.assertEqual([{k:v for k,v in c.items() if k not in NEW} for c in c2],c1);self.assertEqual(u2,u1);return c2,u2
    def test_complete(self):
        c,u=self.same(rows('mean difference 2.49 (SE 0.76, 95% CI 0.99-3.98; p=0.0013)',[('EFFECT_ESTIMATE','mean difference 2.49'),('CONFIDENCE_INTERVAL','95% CI 0.99-3.98'),('P_VALUE','p=0.0013')]))
        self.assertEqual(c[0]['link_status'],'CANDIDATE_CI_AND_P');self.assertEqual(u,[]);self.assertIsNone(c[0]['outcome'])
        self.assertEqual((c[0]['estimate_validity'],c[0]['anchor_kind'],c[0]['interval_type']),('NOT_CHECKED_NO_VALUE','EFFECT_ESTIMATE','CONFIDENCE_INTERVAL'))
    def test_separate(self):
        c,u=self.same(rows('OR=2.1. Another outcome p=.02',[('EFFECT_ESTIMATE','OR=2.1'),('P_VALUE','p=.02')]));self.assertEqual(len(u),1);self.assertEqual(c[0]['link_status'],'ESTIMATE_ONLY');self.assertIsNone(c[0]['interval_type'])
    def test_multiple_estimates(self):
        c,u=self.same(rows('OR=1.2, p=.4; OR=2.1, p=.02',[('EFFECT_ESTIMATE','OR=1.2'),('P_VALUE','p=.4'),('EFFECT_ESTIMATE','OR=2.1'),('P_VALUE','p=.02')]));self.assertEqual([x['linked_statistics'][0]['raw'] for x in c],['p=.4','p=.02'])
    def test_flagged_ci_still_stops_chain(self):
        r=rows('OR=2, 95% CI 3-1; p=.2',[('EFFECT_ESTIMATE','OR=2'),('CONFIDENCE_INTERVAL','95% CI 3-1'),('P_VALUE','p=.2')]);r[1]['flags']=['REVIEW']
        c,u=self.same(r);self.assertEqual(len(u),2);self.assertEqual(c[0]['link_status'],'ESTIMATE_ONLY')
    def test_flagged_p_still_stops_chain(self):
        r=rows(HR,HR_ITEMS);r[2]['flags']=['REVIEW'];c,u=self.same(r);self.assertEqual(c[0]['link_status'],'CANDIDATE_PARTIAL');self.assertEqual([x['kind'] for x in u],['P_VALUE'])
    def test_no_anchor(self):
        r=rows('p=.2',[('P_VALUE','p=.2')]);self.assertEqual(link(r),([],r))
    def test_source_verify(self):
        t='OR=2, p=.2';r=rows(t,[('EFFECT_ESTIMATE','OR=2'),('P_VALUE','p=.2')]);verify_sections(r,{('1',0):('RESULTS',t)});self.assertRaises(ValueError,verify_sections,r,{('1',0):('RESULTS',t+'x')})
    def test_duplicates(self):
        r=rows('p=.2',[('P_VALUE','p=.2')]);self.assertRaises(ValueError,link,r+r)
    def test_no_cross_parenthetical(self):
        self.assertEqual(len(self.same(rows('(OR=2) (p=.2)',[('EFFECT_ESTIMATE','OR=2'),('P_VALUE','p=.2')]))[1]),1)

HR_PARSED={'HR 0.70':{'value':0.70,'ratio_measure':True},'95% CI 0.80-0.95':{'lower':0.80,'upper':0.95}}
class EstimateValidity(unittest.TestCase):
    """C12: validity is judged against the interval actually linked, not copied from extractor flags."""
    def test_outside_linked_interval_flagged_but_linked(self):
        c,u=link(rows(HR,HR_ITEMS,HR_PARSED))
        self.assertEqual(c[0]['link_status'],'CANDIDATE_CI_AND_P');self.assertEqual(u,[]);self.assertEqual(c[0]['estimate_validity'],'FLAGGED:ESTIMATE_OUTSIDE_INTERVAL')
        ok=rows('HR 0.85, 95% CI 0.80-0.95',[('EFFECT_ESTIMATE','HR 0.85'),('CONFIDENCE_INTERVAL','95% CI 0.80-0.95')],{'HR 0.85':{'value':0.85},'95% CI 0.80-0.95':{'lower':0.8,'upper':0.95}})
        self.assertEqual(link(ok)[0][0]['estimate_validity'],'CONSISTENT_WITH_LINKED_INTERVAL')
        neg=rows('mean ratio, 1.95; 95% CI, -2.64 to 6.54',[('EFFECT_ESTIMATE','mean ratio, 1.95'),('CONFIDENCE_INTERVAL','95% CI, -2.64 to 6.54')],{'mean ratio, 1.95':{'value':1.95,'ratio_measure':True},'95% CI, -2.64 to 6.54':{'lower':-2.64,'upper':6.54}})
        self.assertEqual(link(neg)[0][0]['estimate_validity'],'FLAGGED:RATIO_INTERVAL_INCONSISTENT')
    def test_flag_from_another_estimates_interval_is_not_copied(self):
        t='Mortality fell (HR 0.70, p=0.02) and readmission rose (OR 2.0, 95% CI 1.1-3.0).'
        r=rows(t,[('EFFECT_ESTIMATE','HR 0.70'),('P_VALUE','p=0.02'),('EFFECT_ESTIMATE','OR 2.0'),('CONFIDENCE_INTERVAL','95% CI 1.1-3.0')],
               {'HR 0.70':{'value':0.7,'ratio_measure':True},'OR 2.0':{'value':2.0,'ratio_measure':True},'95% CI 1.1-3.0':{'lower':1.1,'upper':3.0}})
        r[0]['flags']=['ESTIMATE_OUTSIDE_INTERVAL']  # extractor compared HR with the OR's interval
        c,_=link(r);self.assertEqual([x['estimate_validity'] for x in c],['NOT_CHECKED_NO_LINKED_INTERVAL','CONSISTENT_WITH_LINKED_INTERVAL'])
        self.assertEqual(c[0]['estimate']['flags'],['ESTIMATE_OUTSIDE_INTERVAL'])  # extractor flag still visible
    def test_association_anchor_is_checked(self):
        r=rows('AUC of 0.95 (95% CI 0.50-0.60).',[('ASSOCIATION_ESTIMATE','AUC of 0.95'),('CONFIDENCE_INTERVAL','95% CI 0.50-0.60')],{'AUC of 0.95':{'value':0.95},'95% CI 0.50-0.60':{'lower':0.5,'upper':0.6}})
        self.assertEqual(link(r)[0][0]['estimate_validity'],'FLAGGED:ESTIMATE_OUTSIDE_INTERVAL')
    def test_v02_mentions_use_first_and_second_bound(self):
        r=rows('OR = 0.32, 95% CI 0.74-0.14',[('EFFECT_ESTIMATE','OR = 0.32'),('CONFIDENCE_INTERVAL','95% CI 0.74-0.14')],{'OR = 0.32':{'value':0.32},'95% CI 0.74-0.14':{'first_bound':0.74,'second_bound':0.14}})
        self.assertEqual(link(r)[0][0]['estimate_validity'],'CONSISTENT_WITH_LINKED_INTERVAL')

class V03Kinds(unittest.TestCase):
    def test_credible_interval(self):
        r=rows('RR 0.98 (95% credible interval, 0.77-1.24; p=0.4)',[('EFFECT_ESTIMATE','RR 0.98'),('CREDIBLE_INTERVAL','95% credible interval, 0.77-1.24'),('P_VALUE','p=0.4')]);c,u=link(r)
        self.assertEqual(c[0]['link_status'],'CANDIDATE_CI_AND_P');self.assertEqual(c[0]['interval_type'],'CREDIBLE_INTERVAL');self.assertEqual(u,[])
        self.assertEqual(v01.link(r)[0][0]['link_status'],'ESTIMATE_ONLY')  # v0.1 stopped at the CrI
    def test_one_interval_only(self):
        r=rows('RR 0.98, 95% CI 0.7-1.2, 95% CrI 0.77-1.24',[('EFFECT_ESTIMATE','RR 0.98'),('CONFIDENCE_INTERVAL','95% CI 0.7-1.2'),('CREDIBLE_INTERVAL','95% CrI 0.77-1.24')]);c,u=link(r)
        self.assertEqual(c[0]['interval_type'],'CONFIDENCE_INTERVAL');self.assertEqual([x['kind'] for x in u],['CREDIBLE_INTERVAL'])
    def test_unlinked_credible_interval_preserved(self):
        r=rows('95% CrI 0.77-1.24',[('CREDIBLE_INTERVAL','95% CrI 0.77-1.24')]);self.assertEqual(link(r),([],r))
    def test_association_anchor(self):
        r=rows('r = 0.50 (p<0.001); AUC of 0.69',[('ASSOCIATION_ESTIMATE','r = 0.50'),('P_VALUE','p<0.001'),('ASSOCIATION_ESTIMATE','AUC of 0.69')]);c,u=link(r)
        self.assertEqual([(x['anchor_kind'],x['link_status']) for x in c],[('ASSOCIATION_ESTIMATE','CANDIDATE_PARTIAL'),('ASSOCIATION_ESTIMATE','ESTIMATE_ONLY')]);self.assertEqual(u,[])
        self.assertEqual((v01.link(r)[0],[x['kind'] for x in v01.link(r)[1]]),([],['P_VALUE']))  # v0.1 had no anchor

class Audit(unittest.TestCase):
    def test_summary_counts_by_validity(self):
        P={**HR_PARSED,'OR 2.0':{'value':2.0,'ratio_measure':True},'95% CrI 1.1-3.0':{'lower':1.1,'upper':3.0},'r = 0.5':{'value':0.5}}
        r=rows(HR+'; OR 2.0, 95% CrI 1.1-3.0; r = 0.5, p=.03',HR_ITEMS+[('EFFECT_ESTIMATE','OR 2.0'),('CREDIBLE_INTERVAL','95% CrI 1.1-3.0'),('ASSOCIATION_ESTIMATE','r = 0.5'),('P_VALUE','p=.03')],P)
        with tempfile.TemporaryDirectory() as d:
            m=Path(d)/'m.jsonl';m.write_text(''.join(json.dumps(x)+'\n' for x in r));s=Path(d)/'s.json'
            s.write_text(json.dumps({'version':'v0.3','schema_version':'quantitative_mentions/3','mentions_by_kind':dict(Counter(x['kind'] for x in r)),'papers_with_numeric_mentions':1,'source_sha256':'x'}))
            rep=audit(m,s,Path(d)/'out');saved=json.loads((Path(d)/'out'/'summary.json').read_text())
            self.assertEqual(rep,saved);self.assertEqual(rep['version'],'v0.2');self.assertEqual(rep['mentions_version'],'v0.3');self.assertEqual(rep['source_verification'],'MENTION_CONTEXT_ONLY')
            self.assertEqual(rep['estimate_validity'],{'CONSISTENT_WITH_LINKED_INTERVAL':1,'FLAGGED:ESTIMATE_OUTSIDE_INTERVAL':1,'NOT_CHECKED_NO_LINKED_INTERVAL':1})
            self.assertEqual(rep['candidate_status_by_validity'],{'CONSISTENT_WITH_LINKED_INTERVAL':{'CANDIDATE_PARTIAL':1},'FLAGGED:ESTIMATE_OUTSIDE_INTERVAL':{'CANDIDATE_CI_AND_P':1},'NOT_CHECKED_NO_LINKED_INTERVAL':{'CANDIDATE_PARTIAL':1}})
            self.assertEqual(rep['anchor_kind'],{'EFFECT_ESTIMATE':2,'ASSOCIATION_ESTIMATE':1});self.assertEqual(rep['linked_interval_type'],{'CONFIDENCE_INTERVAL':1,'CREDIBLE_INTERVAL':1})
            header=(Path(d)/'out'/'pico_review.csv').read_text().splitlines()[0];self.assertIn('estimate_validity,anchor_kind,interval_type',header)
            self.assertRaises(FileExistsError,audit,m,s,Path(d)/'out')
if __name__=='__main__':unittest.main()
