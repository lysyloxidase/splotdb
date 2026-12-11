import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
from scifact_e2e_common import (rrf, select_sentences, gold_for_doc, positive_docs,
    detection_stance, rationale_hits, multiclass)

class EndToEndHelpersTest(unittest.TestCase):
    def setUp(self):
        self.claim = {'evidence': {'1':[{'label':'SUPPORT','sentences':[1,2]}],
                                   '2':[{'label':'CONTRADICT','sentences':[3]}]},
                      'cited_doc_ids':[1,2,3]}

    def test_rrf(self):
        self.assertEqual(rrf(['2','1'],['1','3'])[0], '1')

    def test_sentence_original_order(self):
        self.assertEqual(select_sentences([[.1,.1,.8],[.8,.1,.1],[.1,.8,.1]],2), [1,2])

    def test_known_labels_and_unjudged(self):
        self.assertEqual(gold_for_doc(self.claim,'1'), 'SUPPORT')
        self.assertEqual(gold_for_doc(self.claim,'2'), 'REFUTE')
        self.assertEqual(gold_for_doc(self.claim,'3'), 'INSUFFICIENT_EVIDENCE')
        self.assertEqual(gold_for_doc(self.claim,'4'), 'UNJUDGED')

    def test_positive_docs(self):
        self.assertEqual(positive_docs(self.claim), {'1','2'})

    def test_rationale(self):
        self.assertEqual(rationale_hits(self.claim,'1',[1]), {'any': True, 'complete': False})
        self.assertEqual(rationale_hits(self.claim,'1',[1,2]), {'any': True, 'complete': True})
        self.assertIsNone(rationale_hits(self.claim,'3',[1]))

    def test_two_stage(self):
        self.assertEqual(detection_stance(.3,[.1,.9,0]),'INSUFFICIENT_EVIDENCE')
        self.assertEqual(detection_stance(.8,[.9,.1,0]),'REFUTE')
        self.assertEqual(detection_stance(.8,[.1,.9,0]),'SUPPORT')

    def test_metric_unjudged_rejected(self):
        with self.assertRaises(ValueError):
            multiclass(['UNJUDGED'],['SUPPORT'])

    def test_metrics(self):
        m=multiclass(['SUPPORT','REFUTE','INSUFFICIENT_EVIDENCE'], ['SUPPORT','SUPPORT','INSUFFICIENT_EVIDENCE'])
        self.assertEqual(m['false_support'],1)
        self.assertAlmostEqual(m['accuracy'],2/3)

if __name__=='__main__': unittest.main()
