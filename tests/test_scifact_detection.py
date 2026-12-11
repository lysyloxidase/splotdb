"""No downloads required. Run: python -m unittest discover -s tests -p test_scifact_detection.py -v"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
from scifact_detection_common import (
    make_abstract_pairs, split_by_claim, binary_metrics, multiclass_metrics,
    binary_logits_from_nli, fuse_two_stage, stance_argmax,
    validate_nli_mapping, binary_scores_from_nli_probs,
)


class TestDataPreparation(unittest.TestCase):
    def setUp(self):
        self.corpus = [
            {'doc_id': 111, 'abstract': ['Sentence A.', 'Sentence B.']},
            {'doc_id': 222, 'abstract': ['Another sentence.']},
            {'doc_id': 333, 'abstract': ['Third abstract.']},
        ]

    def test_negative_and_positive_pairs(self):
        claims = [{
            'id': 8, 'claim': 'A scientific claim.', 'cited_doc_ids': [111,222,333],
            'evidence': {'111': [{'label':'CONTRADICT', 'sentences':[0,1]}],
                         '333': [{'label':'SUPPORT','sentences':[0]}]},
        }]
        rows,audit=make_abstract_pairs(claims,self.corpus)
        self.assertEqual(len(rows),3)
        self.assertEqual({r['doc_id']:r['gold'] for r in rows},
                         {'111':'REFUTE','222':'INSUFFICIENT_EVIDENCE','333':'SUPPORT'})
        self.assertEqual(sum(r['binary_gold'] for r in rows),2)
        self.assertEqual(audit['pairs_total'],3)

    def test_missing_or_malformed_annotations_not_mislabeled_as_negative(self):
        rows,_=make_abstract_pairs([{
            'id': 10,'claim':'C','cited_doc_ids':[111,222],
            'evidence':{'111': [],'222':[{'label':'SUPPORT','sentences':[55]}]}
        }],self.corpus)
        self.assertEqual(rows,[])

    def test_empty_evidence_with_citation_is_valid_negative(self):
        rows,_=make_abstract_pairs([{
            'id': 0,'claim':'0-dimensional biomaterials lack inductive properties.',
            'cited_doc_ids':[111],'evidence':{}
        }],self.corpus)
        self.assertEqual(rows[0]['gold'],'INSUFFICIENT_EVIDENCE')

    def test_claim_grouping_reproducible(self):
        rows=[{'claim_id':x,'binary_gold':x%2} for x in range(80)]
        a,b,ids = split_by_claim(rows,0.2,42)
        a2,b2,ids2= split_by_claim(rows,0.2,42)
        self.assertEqual(ids,ids2)
        self.assertEqual(len(b),16)
        self.assertEqual({r['claim_id'] for r in a} & {r['claim_id'] for r in b},set())
        self.assertEqual(len(a2),len(a))

class TestMetrics(unittest.TestCase):
    def test_binary_confusion_and_macro(self):
        m=binary_metrics([1,1,0,0],[1,0,1,0])
        self.assertEqual(m['confusion'],{'tp':1,'fn':1,'fp':1,'tn':1})
        self.assertEqual(m['macro_f1'],0.5)
        self.assertEqual(m['specificity_no_evidence'],0.5)

    def test_multiclass_false_support_counts(self):
        m=multiclass_metrics(['SUPPORT','REFUTE','INSUFFICIENT_EVIDENCE'],
                             ['SUPPORT','SUPPORT','SUPPORT'])
        self.assertEqual(m['false_support_total'],2)
        self.assertEqual(m['refute_as_support'],1)
        self.assertEqual(m['per_class']['REFUTE']['f1'],0)

    def test_two_stage_gating(self):
        self.assertEqual(fuse_two_stage(0.49,.99,.01),'INSUFFICIENT_EVIDENCE')
        self.assertEqual(fuse_two_stage(0.9,.2,.8),'REFUTE')
        self.assertEqual(fuse_two_stage(0.9,.8,.2),'SUPPORT')
        self.assertEqual(stance_argmax(.3,.6,.1),'SUPPORT')
        with self.assertRaises(ValueError): fuse_two_stage(1.1,.8,.2)

    def test_probability_grouping(self):
        p=binary_scores_from_nli_probs([[.2,.3,.5],[.1,.8,.1]])
        self.assertAlmostEqual(p[0],0.5)
        self.assertAlmostEqual(p[1],0.9)

    def test_binary_logits_grouping_preserves_pretrained_output(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch unavailable')
        logits=torch.tensor([[0.2,0.6,0.9],[-2.0,1.4,-1.1]])
        two=binary_logits_from_nli(logits)
        p2=torch.softmax(two,dim=1)[:,1]
        p3=torch.softmax(logits,dim=1)[:,:2].sum(dim=1)
        self.assertTrue(torch.allclose(p2,p3,atol=1e-7))

    def test_label_mapping_checked(self):
        class C:
            id2label={0:'contradiction',1:'entailment',2:'neutral'}
        validate_nli_mapping(C())
        C.id2label={0:'entailment',1:'contradiction',2:'neutral'}
        with self.assertRaises(ValueError): validate_nli_mapping(C())


if __name__=='__main__': unittest.main()
