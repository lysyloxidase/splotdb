import sys, tempfile, json, hashlib, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import splotdb_quantitative_evidence_v03 as q
from splotdb_outcome_linking_v01 import link, verify_sections

CORPUS=Path(__file__).resolve().parents[1]/'data/pubmed_pilot/papers.jsonl'
V04=Path(__file__).resolve().parents[1]/'runs/pubmed_quantitative_v04/numeric_mentions.jsonl'

def paper(text,pmid='1',**kw):
    return {'pmid':pmid,'title':'Example','abstract':text,**kw}
def rows(text):return q.extract(paper(text))
def kinds(text):return [r['kind'] for r in rows(text)]
def rejected(text):return q.extract_with_rejections(paper(text))[1]
def one(text,kind):
    found=[r for r in rows(text) if r['kind']==kind];assert len(found)==1,found;return found[0]

class CompatibilityTests(unittest.TestCase):
    def test_trial(self):
        d={r['kind']:r for r in rows('FINDINGS: The least-squares mean difference between groups was 2·49 (SE 0·76, 95% CI 0·99-3·98; p=0·0013) in favour of treatment.')}
        self.assertEqual(d['EFFECT_ESTIMATE']['parsed']['value'],2.49)
        self.assertEqual(d['CONFIDENCE_INTERVAL']['parsed']['second_bound'],3.98)
        self.assertEqual(d['P_VALUE']['parsed']['value'],.0013)
    def test_negative_reversed_bounds(self):
        r=one('RESULTS: 95% CI −0.69 to −1.07; P = .37.','CONFIDENCE_INTERVAL')
        self.assertEqual((r['parsed']['first_bound'],r['parsed']['lower'],r['parsed']['upper']),(-0.69,-1.07,-0.69))
        self.assertIn('BOUNDS_REVERSED_IN_SOURCE_OR_PARSE_REVIEW',r['flags'])
    def test_p_inequality(self):
        r=[x for x in rows('p<0.001; p ≤ .05; p=2; p=1e-5.') if x['kind']=='P_VALUE']
        self.assertEqual([x['parsed']['value'] for x in r],[.001,.05,.00001])
        self.assertIn('P_OUT_OF_RANGE',[x['reject_reason'] for x in rejected('p=2')])
    def test_ordinary_or(self):
        self.assertEqual(rows('1 or 2 options.'),[])
    def test_provenance(self):
        s='Effect p=0.02 in sample.';r=rows(s)[0]
        self.assertEqual(s[r['start_in_normalized_section']:r['end_in_normalized_section']],r['raw'])
    def test_old_p_inequality_not_effect(self):
        self.assertEqual(kinds('p< OR =0.001'),['P_VALUE'])
        self.assertEqual(one('p< or =0.001','P_VALUE')['parsed']['operator'],'<=')
    def test_library_and_identifiers(self):
        self.assertEqual(one('Natural compound library (n = 9555).','NON_PARTICIPANT_COUNT')['parsed']['count'],9555)
        self.assertEqual(rows('Mutant TDP-43 mice showed an effect.'),[])
        self.assertEqual([x['reject_reason'] for x in rejected('Of Study 16 participants, most benefited.')],['COUNT_STUDY_IDENTIFIER_PREFIX'])

class ParsingFixTests(unittest.TestCase):
    def test_scientific_notation_not_truncated(self):
        r=one('RESULTS: p = 1 × 10−4.','P_VALUE');self.assertAlmostEqual(r['parsed']['value'],1e-4)
        self.assertIn('SCIENTIFIC_NOTATION_PARSED',r['notes'])
        self.assertEqual(kinds('p = 1 x 10^(-4)'),[])
    def test_lost_superscript_recorded(self):
        d=rejected('variants with p values <10-7, of which')
        self.assertEqual(d[0]['reject_reason'],'P_EXPONENT_SUPERSCRIPT_LOST');self.assertEqual(d[0]['possible_value'],1e-7)
    def test_decimal_comma_and_thousands(self):
        self.assertEqual(kinds('p=0,05'),[])
        r=one('95% CI, 1,234 to 2,000 days','CONFIDENCE_INTERVAL')
        self.assertEqual((r['parsed']['first_bound'],r['parsed']['second_bound']),(1234,2000))
        self.assertEqual(kinds('Among 12.5 patients'),[])
    def test_unicode_dashes(self):
        for dash in '‐‑‒':
            r=one(f'95% CI {dash}0.5 to 0.3','CONFIDENCE_INTERVAL')
            self.assertEqual(r['parsed']['first_bound'],-0.5);self.assertIn('NON_ASCII_DASH_INTERPRETED',r['notes'])
    def test_ci_level_not_effect(self):
        self.assertEqual(kinds('The hazard ratio 95% CI 0.5-0.9; p=0.01'),['CONFIDENCE_INTERVAL','P_VALUE'])
    def test_colon_needs_value_word(self):
        self.assertEqual(kinds('Group p: 0.5 mg'),[]);self.assertEqual(kinds('p-value: 0.03'),['P_VALUE'])
    def test_p_range_not_truncated(self):
        self.assertEqual(kinds('p = 0.001-0.01'),[])

class RecallTests(unittest.TestCase):
    def test_jama_comma(self):
        r=one('or death (HR, 0.36; 95% CI, 0.15-0.85; P = .02).','EFFECT_ESTIMATE')
        self.assertEqual((r['parsed']['measure_as_written'],r['parsed']['value']),('HR',0.36))
        self.assertEqual(one('(hazard ratio, 0.48; 95% CI, 0.31-0.72)','EFFECT_ESTIMATE')['parsed']['value'],0.48)
    def test_abbreviation_needs_adjacent_statistic(self):
        self.assertEqual(one('effect (HR 0.28, 95% CI 0.12-0.63; p = 0.002)','EFFECT_ESTIMATE')['parsed']['value'],0.28)
        self.assertEqual(kinds('Patients with HR 2 were excluded.'),[])
        self.assertEqual([x['reject_reason'] for x in rejected('a difference of 2.78 (mITT) and 3.28')],['NO_ADJACENT_INTERVAL_SE_OR_P'])
    def test_difference_with_unit(self):
        r=one('(difference, 1.2 points; 95% confidence interval [CI], -3.2 to 5.5)','EFFECT_ESTIMATE')
        self.assertEqual((r['parsed']['value'],r['parsed']['unit'],r['raw']),(1.2,'points','difference, 1.2 points'))
        r=one('(LS mean difference, 2.46 kg; 95% CI, 0.15-4.76 kg)','CONFIDENCE_INTERVAL');self.assertEqual(r['parsed']['bound_unit'],'kg')
    def test_adjusted_measure_as_written(self):
        r=one('adjusted odds ratio = 0.6','EFFECT_ESTIMATE')
        self.assertEqual(r['parsed']['measure_as_written'],'adjusted odds ratio');self.assertTrue(r['parsed']['adjusted_as_written'])
    def test_interval_variants(self):
        r=one('win ratio of 0.91; 95% CI of win ratio, 0.77-1.10; P = .11','CONFIDENCE_INTERVAL')
        self.assertEqual(r['parsed']['interval_of'],'win ratio')
        self.assertEqual(one('(42.0%, 95% CI 30.4% to 53.6%)','CONFIDENCE_INTERVAL')['parsed']['bound_unit'],'%')
        self.assertEqual(kinds('DRR was 0.98 (95% credible interval, 0.77-1.24)'),['EFFECT_ESTIMATE','CREDIBLE_INTERVAL'])
    def test_association(self):
        self.assertEqual(one('(r = -0.335, p = 0.018)','ASSOCIATION_ESTIMATE')['parsed']['value'],-0.335)
        self.assertEqual(one('yielded an AUC of 0.595 (95% CI','ASSOCIATION_ESTIMATE')['parsed']['value'],0.595)
        self.assertEqual(kinds('AUC = 1,047 ng.hr.mL-1'),[])
    def test_counts(self):
        self.assertEqual([r['parsed']['count'] for r in rows('In 424 unrelated Chinese sporadic ALS subjects and 204 healthy controls.')],[424,204])
        r=one('Seventy subjects were screened.','SAMPLE_SIZE_MENTION')
        self.assertEqual((r['parsed']['count'],r['count_role_hint']),(70,'SCREENED'));self.assertIn('SPELLED_OUT_NUMBER',r['notes'])
        self.assertEqual(one('In the trial 120 patients were randomized.','SAMPLE_SIZE_MENTION')['parsed']['count'],120)
    def test_proportion_kept_with_numerator(self):
        r=one('After 12 months, 45 of 78 patients (58 percent) were alive.','SAMPLE_SIZE_MENTION')
        self.assertEqual((r['parsed']['numerator'],r['parsed']['count'],r['count_role_hint']),(45,78,'PROPORTION_DENOMINATOR'))
        r=one('Overall, 95/108 participants (88%) enrolled.','SAMPLE_SIZE_MENTION');self.assertEqual(r['parsed']['numerator'],95)
        self.assertEqual(one('A trial of 80 ALS participants.','SAMPLE_SIZE_MENTION')['count_role_hint'],'ENROLLED_OR_TOTAL')
    def test_animals(self):
        self.assertEqual(kinds('We treated 43 mice.'),['ANIMAL_COUNT'])
        self.assertEqual(one('transgenic group (Tg, n = 24)','SAMPLE_SIZE_MENTION')['count_role_hint'],'POSSIBLE_ANIMAL')
    def test_p_notes_not_flags(self):
        r=one('miR-199a-3p, -1.87; FDR P = .004','P_VALUE')
        self.assertEqual(r['flags'],[]);self.assertIn('P_ADJUSTED_OR_MULTIPLICITY_CONTEXT',r['notes'])
        self.assertIn('P_COLLECTIVE_OVER_TESTS',one('not associated (all p > 0.05)','P_VALUE')['notes'])

class ScopeTests(unittest.TestCase):
    def test_labels(self):
        sec=lambda label:q.extract(paper('',abstract_sections=[{'label':label,'text':'p=0.1'}]))[0]['scope']
        self.assertEqual(sec('KEY RESULTS'),'RESULTS_SECTION');self.assertEqual(sec('METHODS AND FINDINGS'),'MIXED_RESULTS_SECTION')
        self.assertEqual(sec('RECENT FINDINGS'),'OTHER_OR_UNKNOWN_SECTION');self.assertEqual(sec(''),'UNSTRUCTURED_ABSTRACT')
    def test_inline_heading(self):
        p=paper('',abstract_sections=[{'label':'','text':'Methods: we did it. Results: 565 patients were randomized (p = 0.2).'}])
        r=[x for x in q.extract(p) if x['kind']=='P_VALUE'][0]
        self.assertEqual(r['scope'],'RESULTS_SECTION');self.assertIn('INLINE_RESULTS_HEADING',r['notes'])

class ContractTests(unittest.TestCase):
    def test_outcome_linking_contract(self):
        text='RESULTS: slower decline (difference, 1.2 points; 95% CI, -3.2 to 5.5; P = .02) and (HR, 0.36; 95% CI, 0.15-0.85; P = .02).'
        p=paper(text);r=q.extract(p)
        verify_sections(r,{('1',i):(label,content) for i,(label,content) in enumerate(q.sections(p))})
        c,u=link(r);self.assertEqual([x['link_status'] for x in c],['CANDIDATE_CI_AND_P']*2);self.assertEqual(u,[])
    def test_audit_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'papers.jsonl';p.write_text(json.dumps(paper('RESULTS: p=.05; 45 of 78 patients; HR 2 here.'))+'\n');before=p.read_bytes()
            s=q.audit(p,Path(d)/'a',created_utc='T');q.audit(p,Path(d)/'b',created_utc='T')
            self.assertEqual(before,p.read_bytes())
            for name in ('numeric_mentions.jsonl','rejected_candidates.jsonl','numeric_mentions.csv','rejected_candidates.csv'):
                self.assertEqual((Path(d)/'a'/name).read_bytes(),(Path(d)/'b'/name).read_bytes())
                self.assertEqual(s['outputs'][name]['sha256'],hashlib.sha256((Path(d)/'a'/name).read_bytes()).hexdigest())
            self.assertEqual(s['version'],'v0.3');self.assertNotIn('edaravone_regression',s)
            self.assertEqual(s['mentions_by_kind'],{'P_VALUE':1,'SAMPLE_SIZE_MENTION':1})
            self.assertEqual(s['rejected_by_reason'],{'NO_ADJACENT_INTERVAL_SE_OR_P':1})
            with self.assertRaises(FileExistsError):q.audit(p,Path(d)/'a')

class VerificationFindingTests(unittest.TestCase):
    def test_no_crash_on_hostile_input(self):
        for t in ['p = 1 × 10^400','p = 1 × 10−'+'9'*50,'ſix patients','fİve patients','12'+'0'*5000+' patients']:
            rows(t)
        self.assertEqual([x['reject_reason'] for x in rejected('p = 1 × 10^400')],['P_OUT_OF_RANGE'])
    def test_silent_wrong_values_blocked(self):
        self.assertEqual(kinds('A total of 10 000 patients were enrolled.'),[])
        self.assertEqual([x['reject_reason'] for x in rejected('Two hundred and fifty patients')],['COUNT_MULTIPLIER_UNPARSED'])
        self.assertEqual(kinds('One hundred patients were enrolled.'),[])
        self.assertEqual(kinds('p = 1 10−4'),[]);self.assertEqual(kinds('p=0.05%'),[])
        for d in '‒﹣－—':self.assertEqual(kinds(f'TDP{d}43 mice'),[])
    def test_spelled_numbers(self):
        self.assertEqual(one('twenty‐one patients','SAMPLE_SIZE_MENTION')['parsed']['count'],21)
        r=one('compared with nine (33%) of 27 patients','SAMPLE_SIZE_MENTION');self.assertEqual(r['parsed']['numerator'],9)
        self.assertEqual(one('45 out of 78 patients','SAMPLE_SIZE_MENTION')['parsed']['numerator'],45)
    def test_recovered_forms(self):
        r=one("Cliff's delta comparing the two groups was 0·039 (95% CI -0·116 to 0·194).",'EFFECT_ESTIMATE')
        self.assertEqual(r['parsed']['value'],0.039);self.assertIn('MEASURE_VALUE_GAP',r['notes'])
        self.assertEqual(one('The estimated median DRR common to ALSFRS-R and survival was 1.04 (95% credible interval, 0.83-1.32)','EFFECT_ESTIMATE')['parsed']['value'],1.04)
        self.assertEqual(one('maintained a difference (7.92 points; 95% CI, 2.25 to 13.60; P = .007)','EFFECT_ESTIMATE')['parsed']['value'],7.92)
        self.assertEqual(kinds('no significant difference (1·37 [0·68-2·75], p=0·38)'),['P_VALUE'])
        self.assertEqual([r['parsed']['count'] for r in rows('reported in 58 (84%) patients receiving edaravone')],[58])
        r=one('Of 73 screened, 69 were randomized.','SAMPLE_SIZE_MENTION');self.assertIn('COUNT_NOUN_ELIDED',r['notes'])
        self.assertEqual(r['count_role_hint'],'ENROLLED_OR_TOTAL')
        self.assertEqual(rows('69 were randomly assigned to receive edaravone, and 68 were randomly assigned to receive placebo.')[0]['count_role_hint'],'ARM_OR_CONTROL_GROUP')
        self.assertEqual(kinds('P＜0.05'),['P_VALUE']);self.assertEqual(kinds('P interaction = 0.03'),['P_VALUE'])
    def test_ci_label_not_estimate(self):
        self.assertEqual(kinds('win ratio of 0.91 (95% CI for win ratio, 0.77-1.10; P = .11)'),['EFFECT_ESTIMATE','CONFIDENCE_INTERVAL','P_VALUE'])
    def test_consistency_flags(self):
        r=one('(mean ratio, 1.95; 95% CI, -2.64 to 6.54; P = .40)','EFFECT_ESTIMATE');self.assertIn('RATIO_INTERVAL_INCONSISTENT',r['flags'])
        self.assertIn('NO_LABELLED_ESTIMATE_BEFORE',one('was 2 percentage points (95% confidence interval [CI], -18 to 27)','CONFIDENCE_INTERVAL')['notes'])
        self.assertEqual(one('p = 0.000','P_VALUE')['notes'],['P_ZERO_AS_WRITTEN_OR_UNDERFLOW'])
    def test_threshold_reason(self):
        self.assertEqual([x['reject_reason'] for x in rejected('38 variants had OR <1 in genes')],['THRESHOLD_COMPARISON'])
        self.assertEqual(rejected('classified as HR-ALS for both placebo (64%, 18/28)'),[])
    def test_linear_enough(self):
        import time;t=time.time();rows('p=0.01; '*2000);self.assertLess(time.time()-t,5)

@unittest.skipUnless(CORPUS.is_file() and V04.is_file(),'local PubMed corpus and v0.2 run not available')
class CorpusRegressionTests(unittest.TestCase):
    def test_v02_p_values_and_intervals_retained(self):
        from splotdb_clinical_evidence_v01 import read_papers
        new=[r for p in read_papers(CORPUS) for r in q.extract(p)]
        old=[json.loads(x) for x in V04.read_text(encoding='utf-8').splitlines()]
        key=lambda r:(r['pmid'],r['section_index'],r['start_in_normalized_section'],r['kind'])
        got={key(r):r for r in new}
        for r in old:
            if r['kind'] in ('P_VALUE','CONFIDENCE_INTERVAL'):
                self.assertIn(key(r),got,r['raw']);self.assertTrue(got[key(r)]['raw'].startswith(r['raw']))
            if r['kind']=='P_VALUE':self.assertEqual(got[key(r)]['parsed'],r['parsed'])

if __name__=='__main__':unittest.main()
