"""Offline regression tests (no model downloads, no PubMed calls)."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
# The user has v0.1 installed in tools/. Use the exact dependency here in standalone tests.
OLD=ROOT.parent/'splotdb_clinical_evidence_v01'/'tools'
if OLD.is_dir():sys.path.insert(1,str(OLD))
else:
    # On Mac, scripts are installed in the same tools/ folder.
    pass
import splotdb_clinical_evidence_v02 as v

CLAIM='Edaravone slows functional decline in patients with amyotrophic lateral sclerosis.'


def paper(pmid, title, abstract, types=None):
    return {'pmid':str(pmid),'title':title,'abstract':abstract,
            'publication_types':types or ['Journal Article']}

RCT=paper(28522181,'Safety and efficacy of edaravone in well defined patients with amyotrophic lateral sclerosis: a randomised, double-blind, placebo-controlled trial.',
    'BACKGROUND: In a previous phase 3 study in patients with ALS, edaravone did not show a significant difference in the ALSFRS-R score compared with placebo. '
    'METHODS: In this phase 3, randomised, double-blind study patients were randomly assigned to receive 60 mg edaravone or placebo. '
    'FINDINGS: Difference between groups 2.49 points (95% CI 0.99-3.98; p=0.0013) in favour of edaravone. '
    'INTERPRETATION: Edaravone showed efficacy in a small subset of people with ALS, showing a significantly smaller decline of ALSFRS-R compared with placebo. This does not establish effectiveness in wider populations.',
    ['Clinical Trial, Phase III','Randomized Controlled Trial'])

COHORT=paper(35006266,'Safety and Effectiveness of Long-term Intravenous Administration of Edaravone for Treatment of Patients With Amyotrophic Lateral Sclerosis.',
    'IMPORTANCE: Edaravone showed a short-term beneficial effect in a selected trial population. '
    'METHODS: Patients were propensity score matched with patients receiving standard therapy. '
    'RESULTS: Disease progression among 116 patients treated with edaravone did not differ from 116 patients treated with standard therapy. '
    'CONCLUSIONS AND RELEVANCE: This cohort study using propensity score matching found that, although treatment was feasible, it was not associated with any disease-modifying benefit.',
    ['Randomized Controlled Trial','Journal Article'])

POSTHOC=paper(41653003,'Study 19 (MCI186-19) Post Hoc Analyses.',
    'BACKGROUND: Several post hoc analyses of Study MCI186-19, the pivotal phase 3 RCT, have been performed. '
    'CONCLUSIONS: Collectively, these findings reinforce the long-term clinical benefit of edaravone and demonstrate that it may offer benefits across a spectrum of ALS disease trajectories.',
    ['Randomized Controlled Trial','Clinical Trial, Phase III'])

GENERAL=paper(41653008,'Generalizability of Edaravone Efficacy.',
    'The pivotal Study 19 trial demonstrated efficacy. To evaluate the generalizability of Study 19 results, subsequent post hoc analyses assessed efficacy in broader ALS populations. '
    'One machine learning analysis retrospectively applied a model to Study 16 data. '
    'These findings support the potential benefit of edaravone in a wider range of patients with ALS.',
    ['Randomized Controlled Trial','Clinical Trial, Phase III'])

STAGING=paper(33109706,'Clinical staging in amyotrophic lateral sclerosis: analysis of Edaravone Study 19.',
    "OBJECTIVE: This was a post hoc analysis of the Edaravone Phase III Study MCI186-19 (Study 19). "
    "RESULTS: The percentage of patients who experienced progression in King's stage was lower for edaravone than placebo. An analysis of MiToS staging showed no difference between treatment arms during double-blind treatment. "
    "CONCLUSIONS: These findings may support the use of staging systems as end points in ALS trials.",
    ['Randomized Controlled Trial','Clinical Trial, Phase III'])


class ClinicalV02Tests(unittest.TestCase):
    def test_primary_trial_stays_rct_even_if_background_mentions_posthoc(self):
        self.assertEqual(v.infer_design(RCT)['design'],'RANDOMIZED_CONTROLLED_TRIAL')
    def test_prior_negative_result_does_not_override_current_positive_trial(self):
        self.assertEqual(v.extract_outcome(RCT)['abstract_outcome_status'],'BENEFIT_REPORTED')
    def test_parent_trial_link_via_nct(self):
        x=dict(RCT);x['abstract']+=' This trial is registered NCT01492686.'
        self.assertIn('MCI186-19',v.parent_study(x)['study_groups_mentioned'])
    def test_cohort_overrides_misleading_pubmed_rct_tag(self):
        d=v.infer_design(COHORT)
        self.assertEqual(d['design'],'OBSERVATIONAL_STUDY')
        self.assertIn('PUBMED_RCT_TAG_DESCRIBES_UNDERLYING_TRIAL_OR_CONFLICTS_WITH_ABSTRACT',d['design_flags'])
    def test_cohort_extracts_negative_outcome_from_conclusion(self):
        self.assertEqual(v.extract_outcome(COHORT)['abstract_outcome_status'],'NO_DEMONSTRATED_BENEFIT')
    def test_cohort_model_support_mismatch_but_prediction_preserved(self):
        r=v.annotate_result(CLAIM, {'prediction':'SUPPORT','pmid':'35006266'}, COHORT)
        self.assertEqual(r['prediction'],'SUPPORT')
        self.assertIn('POSSIBLE_MODEL_SUPPORT_OUTCOME_MISMATCH',r['clinical_evidence_v02']['flags'])
        self.assertEqual(r['clinical_evidence_v02']['truth_label'],'NOT_ANNOTATED')
    def test_posthoc_title_overrides_rct_meta(self):
        self.assertEqual(v.infer_design(POSTHOC)['design'],'POST_HOC_OR_SECONDARY_ANALYSIS')
    def test_posthoc_support_summary_vs_model_refute(self):
        r=v.annotate_result(CLAIM, {'prediction':'REFUTE','pmid':'41653003'}, POSTHOC)
        self.assertEqual(r['clinical_evidence_v02']['abstract_outcome_status'],'BENEFIT_REPORTED')
        self.assertIn('POSSIBLE_MODEL_REFUTE_OUTCOME_MISMATCH',r['clinical_evidence_v02']['flags'])
        self.assertEqual(r['prediction'],'REFUTE')
    def test_generalizability_posthoc_summary_not_new_rct(self):
        self.assertEqual(v.infer_design(GENERAL)['design'],'POST_HOC_OR_SECONDARY_ANALYSIS')
    def test_potential_benefit_is_not_proven_effect(self):
        self.assertEqual(v.extract_outcome(GENERAL)['abstract_outcome_status'],'POTENTIAL_BENEFIT_ONLY')
    def test_staging_posthoc_is_secondary(self):
        self.assertEqual(v.infer_design(STAGING)['design'],'POST_HOC_OR_SECONDARY_ANALYSIS')
    def test_staging_mixed_endpoints(self):
        self.assertEqual(v.extract_outcome(STAGING)['abstract_outcome_status'],'MIXED_OR_ENDPOINT_DEPENDENT')
    def test_links_study16_19_but_does_not_claim_independence(self):
        st=v.parent_study(GENERAL)
        self.assertEqual(st['study_groups_mentioned'],['MCI186-16','MCI186-19'])
        self.assertFalse(st['independence_verified'])
    def test_review_metadata(self):
        p=paper(22,'Mitochondrial cure', 'In this review we survey ALS mice.', ['Review'])
        self.assertEqual(v.infer_design(p)['design'],'REVIEW')
    def test_no_result_unstructured_is_not_negative(self):
        self.assertEqual(v.extract_outcome(paper(22,'Mitochondria','ALS involves mitochondrial dysfunction.'))['abstract_outcome_status'],'NOT_EXTRACTED')
    def test_case_report_is_not_trial(self):
        self.assertEqual(v.infer_design(paper(12,'Case','Data', ['Case Reports']))['design'],'CASE_REPORT')
    def test_no_auto_refute_for_no_effect(self):
        r=v.annotate_result(CLAIM,{'prediction':'SUPPORT'},COHORT)
        self.assertNotIn('REFUTE', r['clinical_evidence_v02']['abstract_outcome_status'])
    def test_absence_of_evidence_not_truth(self):
        r=v.annotate_result(CLAIM,{'prediction':'UNCERTAIN'}, {'title':'A','abstract':'we discuss ALS'})
        self.assertEqual(r['reference_label'] if 'reference_label' in r else 'NOT_ANNOTATED','NOT_ANNOTATED')
        self.assertEqual(r['clinical_evidence_v02']['independent_primary_confirmation'],'NOT_DETERMINED')
    def test_section_extractor_priority(self):
        p={'abstract_sections':[{'label':'BACKGROUND','text':'Prior trial had no significant difference'},
                                {'label':'CONCLUSIONS','text':'Edaravone showed efficacy'}],
           'abstract':'Ignored'}
        self.assertEqual(v.extract_outcome(p)['abstract_outcome_status'],'BENEFIT_REPORTED')
    def test_read_only_audit_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            inp=Path(tmp)/'papers.jsonl';out=Path(tmp)/'out'
            inp.write_text(''.join(json.dumps(p)+'\n' for p in [RCT,COHORT,POSTHOC,GENERAL,STAGING]),encoding='utf-8')
            before=inp.read_bytes()
            report=v.audit_papers(inp,out)
            self.assertEqual(report['papers'],5)
            self.assertEqual(report['pubmed_rct_tag_conflicts'],4)
            self.assertTrue((out/'design_outcome_audit.csv').exists())
            self.assertEqual(inp.read_bytes(),before)
            with self.assertRaises(FileExistsError):v.audit_papers(inp,out)
    def test_no_fabricated_study_group(self):
        p=paper(17,'ALS','Mitochondrial dysfunction associated with disease.')
        self.assertEqual(v.parent_study(p)['study_groups_mentioned'],[])
    def test_rct_label_not_auto_proof(self):
        result=v.annotate_result(CLAIM,{'prediction':'SUPPORT'},RCT)
        self.assertFalse(result['clinical_evidence_v02']['causal_effect_established'])
        self.assertEqual(result['clinical_evidence_v02']['independent_primary_confirmation'],'NOT_DETERMINED')

    def test_retraction_cannot_be_overridden_by_design_heuristics(self):
        for source in (RCT, COHORT, POSTHOC):
            source = dict(source, retraction_flag=True)
            result = v.infer_design(source)
            self.assertEqual(result['design'], 'RETRACTION_OR_WITHDRAWAL')
            self.assertFalse(result['primary_study'])

    def test_unlabelled_native_section_is_analyzed_as_unstructured(self):
        result = v.extract_outcome({'abstract_sections': [
            {'label': '', 'text': 'Edaravone showed efficacy.'}]})
        self.assertEqual(result['abstract_outcome_status'], 'BENEFIT_REPORTED')

    def test_negated_benefit_is_not_reported_as_positive(self):
        for text in ('No benefit of edaravone was found.',
                     'Treatment was not associated with improved survival.',
                     'Treatment did not show improved survival.'):
            with self.subTest(text=text):
                result = v.extract_outcome({'abstract': 'CONCLUSIONS: ' + text})
                self.assertEqual(result['abstract_outcome_status'], 'NO_DEMONSTRATED_BENEFIT')

    def test_separate_positive_endpoint_survives_negation(self):
        result = v.extract_outcome({'abstract': 'RESULTS: Treatment was not associated with improved survival, but showed a slower functional decline.'})
        self.assertEqual(result['abstract_outcome_status'], 'MIXED_OR_ENDPOINT_DEPENDENT')


if __name__=='__main__':unittest.main()
