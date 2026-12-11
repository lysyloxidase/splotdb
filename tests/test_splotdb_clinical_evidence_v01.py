"""Offline tests, do not download models or call PubMed."""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

FILE=Path(__file__).resolve().parents[1]/'tools'/'splotdb_clinical_evidence_v01.py'
spec=importlib.util.spec_from_file_location('splotdb_clinical_evidence_v01',FILE)
m=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=m
spec.loader.exec_module(m)

class ClinicalEvidenceTests(unittest.TestCase):
    def test_review_metadata_wins_over_animal_text(self):
        a=m.study_design({'publication_types':['Review','Journal Article'],'abstract':'In ALS mice we observed changes.'})
        self.assertEqual((a['design'],a['basis']),('REVIEW','PUBMED_METADATA'))
    def test_meta_review(self):
        self.assertEqual(m.study_design({'publication_types':['Meta-Analysis']})['design'],'SYSTEMATIC_REVIEW_OR_META_ANALYSIS')
    def test_rct_pubmed(self):
        self.assertEqual(m.study_design({'publication_types':['Randomized Controlled Trial']})['design'],'RANDOMIZED_CONTROLLED_TRIAL')
    def test_clinical_trial(self):
        self.assertEqual(m.study_design({'publication_types':['Clinical Trial']})['design'],'CLINICAL_TRIAL')
    def test_review_title_heuristic(self):
        r=m.study_design({'publication_types':['Journal Article'],'title':'A review: ALS mitochondria'})
        self.assertEqual(r['design'],'REVIEW');self.assertEqual(r['basis'],'TITLE_ABSTRACT_HEURISTIC')
    def test_preclinical_animal(self):
        self.assertEqual(m.study_design({'abstract':'Our data from ALS mice demonstrates neuronal loss.'})['design'],'PRECLINICAL_ANIMAL')
    def test_unknown_generic_journal(self):
        self.assertEqual(m.study_design({'publication_types':['Journal Article']})['design'],'UNKNOWN')
    def test_retraction(self):
        self.assertTrue(m.study_design({'publication_types':['Retracted Publication','Review']})['retraction_flag'])
    def test_no_automatic_efficacy(self):
        result=m.annotate_result('Restoring mitochondrial function has been proven to cure ALS in humans.',
                    {'prediction':'SUPPORT','pmid':'12345'}, {'publication_types':['Review']})
        self.assertEqual(result['prediction'],'SUPPORT')
        self.assertEqual(result['clinical_evidence']['clinical_effect_status'],'NOT_ASSESSED')
        self.assertIn('CURE_ENDPOINT_REQUIRES_DIRECT_HUMAN_OUTCOME_EVIDENCE',result['clinical_evidence']['flags'])
        self.assertEqual(result['clinical_evidence']['reference_label'],'NOT_ANNOTATED')
    def test_mechanistic_claim(self):
        self.assertEqual(m.claim_scope('Mitochondrial dysfunction contributes to motor neuron degeneration.'),'OTHER_OR_UNDETERMINED_CLAIM')
    def test_audit_offline(self):
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'papers.jsonl';out=Path(td)/'audit'
            records=[{'pmid':'1','title':'The role of mitochondria','abstract':'In this review we describe ALS','publication_types':['Review']},
                     {'pmid':'2','title':'An experiment','abstract':'ALS mice showed phenotype','publication_types':['Journal Article']}]
            src.write_text(''.join(json.dumps(r)+'\n' for r in records))
            report=m.audit_papers(src,out)
            self.assertEqual(report['papers'],2)
            self.assertEqual(report['designs']['REVIEW'],1)
            self.assertTrue((out/'publication_designs.csv').exists())
            with self.assertRaises(FileExistsError):m.audit_papers(src,out)
    def test_duplicate_pmids_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'papers.jsonl'
            src.write_text('{"pmid":"1"}\n{"pmid":"1"}\n')
            with self.assertRaises(ValueError):m.read_papers(src)
    def test_unknown_never_becomes_annotated(self):
        r=m.annotate_result('X',{'prediction':'REFUTE'},metadata={})
        self.assertEqual(r['clinical_evidence']['reference_label'],'NOT_ANNOTATED')
        self.assertEqual(r['clinical_evidence']['design'],'UNKNOWN')

if __name__=='__main__':unittest.main()
