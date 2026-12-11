import sys,unittest,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from splotdb_outcome_linking_v01 import link,verify_sections

def rows(text,items):
    result=[];pos=0
    for kind,raw in items:
        a=text.index(raw,pos);b=a+len(raw);pos=b
        result.append(dict(pmid='1',section='RESULTS',section_index=0,start_in_normalized_section=a,end_in_normalized_section=b,kind=kind,raw=raw,parsed={},flags=[],context=text[max(0,a-220):b+220],section_sha256=hashlib.sha256(text.encode()).hexdigest(),scope='RESULTS_SECTION'))
    return result
class Tests(unittest.TestCase):
    def test_complete(self):
        r=rows('mean difference 2.49 (SE 0.76, 95% CI 0.99-3.98; p=0.0013)', [('EFFECT_ESTIMATE','mean difference 2.49'),('CONFIDENCE_INTERVAL','95% CI 0.99-3.98'),('P_VALUE','p=0.0013')]);c,u=link(r);self.assertEqual(c[0]['link_status'],'CANDIDATE_CI_AND_P');self.assertEqual(u,[]);self.assertIsNone(c[0]['outcome'])
    def test_separate(self):
        r=rows('OR=2.1. Another outcome p=.02',[('EFFECT_ESTIMATE','OR=2.1'),('P_VALUE','p=.02')]);c,u=link(r);self.assertEqual(len(u),1);self.assertEqual(c[0]['link_status'],'ESTIMATE_ONLY')
    def test_multiple_estimates(self):
        r=rows('OR=1.2, p=.4; OR=2.1, p=.02',[('EFFECT_ESTIMATE','OR=1.2'),('P_VALUE','p=.4'),('EFFECT_ESTIMATE','OR=2.1'),('P_VALUE','p=.02')]);c,u=link(r);self.assertEqual([x['linked_statistics'][0]['raw'] for x in c],['p=.4','p=.02'])
    def test_flagged_ci(self):
        r=rows('OR=2, 95% CI 3-1; p=.2',[('EFFECT_ESTIMATE','OR=2'),('CONFIDENCE_INTERVAL','95% CI 3-1'),('P_VALUE','p=.2')]);r[1]['flags']=['REVIEW'];c,u=link(r);self.assertEqual(len(u),2)
    def test_no_anchor(self):
        r=rows('p=.2',[('P_VALUE','p=.2')]);self.assertEqual(link(r),([],r))
    def test_source_verify(self):
        t='OR=2, p=.2';r=rows(t,[('EFFECT_ESTIMATE','OR=2'),('P_VALUE','p=.2')]);verify_sections(r,{('1',0):('RESULTS',t)});self.assertRaises(ValueError,verify_sections,r,{('1',0):('RESULTS',t+'x')})
    def test_duplicates(self):
        r=rows('p=.2',[('P_VALUE','p=.2')]);self.assertRaises(ValueError,link,r+r)
    def test_no_cross_parenthetical(self):
        r=rows('(OR=2) (p=.2)',[('EFFECT_ESTIMATE','OR=2'),('P_VALUE','p=.2')]);self.assertEqual(len(link(r)[1]),1)
if __name__=='__main__':unittest.main()
