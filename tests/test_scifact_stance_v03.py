import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
from scifact_stance_v03_common import (
    make_gold_rationales,three_way_claim_split,split_examples,binary_metrics,choose_new,eval_e2e)

class StanceTests(unittest.TestCase):
    def test_gold_rationales_multi_sentence(self):
        claims=[{'id':1,'claim':'c1','evidence':{'42':[{'label':'CONTRADICT','sentences':[2,0]}]}}]
        corpus=[{'doc_id':42,'abstract':['one','two','three']}]
        rows,audit=make_gold_rationales(claims,corpus)
        self.assertEqual((rows[0]['premise'],rows[0]['gold'],rows[0]['sentence_ids']),('one three','REFUTE',[0,2]))
    def test_disallow_empty_neutral_as_stance(self):
        claims=[{'id':1,'claim':'c1','evidence':{},'cited_doc_ids':[42]}]
        rows,audit=make_gold_rationales(claims,[{'doc_id':42,'abstract':['x']}])
        self.assertEqual(rows,[])
    def test_conflicts_not_trained(self):
        claims=[{'id':1,'claim':'c1','evidence':{'42':[{'label':'SUPPORT','sentences':[0]},{'label':'CONTRADICT','sentences':[0]}]}}]
        rows,audit=make_gold_rationales(claims,[{'doc_id':42,'abstract':['x']}])
        self.assertEqual(len(rows),0)
        self.assertEqual(audit['conflicting_or_unknown_labels'],1)
    def test_split_disjoint_deterministic(self):
        ids=list(range(809));a=three_way_claim_split(ids);b=three_way_claim_split(ids)
        self.assertEqual(a,b)
        self.assertTrue(a['train'].isdisjoint(a['test']))
        self.assertEqual(set().union(*a.values()),set(ids))
    def test_split_examples(self):
        spl=three_way_claim_split(range(40))
        rows=[{'claim_id':i} for i in range(40)]
        d=split_examples(rows,spl)
        self.assertEqual(sum(len(v) for v in d.values()),40)
    def test_binary_confusion(self):
        m=binary_metrics(['REFUTE','REFUTE','SUPPORT'],['SUPPORT','REFUTE','SUPPORT'])
        self.assertEqual(m['refute_as_support'],1)
        self.assertAlmostEqual(m['accuracy'],2/3)
    def test_uncertain_on_conflict(self):
        self.assertEqual(choose_new(.98,.45,.55,.8),'UNCERTAIN')
        self.assertEqual(choose_new(.2,.01,.99,.8),'INSUFFICIENT_EVIDENCE')
        self.assertEqual(choose_new(.98,.85,.15,.8),'REFUTE')
    def test_unjudged_not_scored_as_negative(self):
        rows=[{'gold':'UNJUDGED','claim_id':'1'},{'gold':'REFUTE','claim_id':'2'},{'gold':'SUPPORT','claim_id':'3'}]
        m=eval_e2e(rows,['SUPPORT','SUPPORT','SUPPORT'],{2,3})
        self.assertEqual(m['judged_pairs'],2)
        self.assertEqual(m['false_support_judged'],1)
        self.assertEqual(m['unjudged_support_predictions'],1)
        self.assertEqual(m['success_annotated_claims'],1)
    def test_uncertain_reduces_coverage(self):
        rows=[{'gold':'REFUTE','claim_id':'2'},{'gold':'SUPPORT','claim_id':'3'}]
        m=eval_e2e(rows,['UNCERTAIN','SUPPORT'],{2,3})
        self.assertEqual(m['coverage_judged'],.5)

    def test_evaluation_rejects_missing_predictions_and_unknown_labels(self):
        rows = [{'gold': 'SUPPORT', 'claim_id': '1'}]
        for predictions in ([], ['SUPPORT', 'REFUTE'], ['TYPO']):
            with self.subTest(predictions=predictions), self.assertRaises(ValueError):
                eval_e2e(rows, predictions, {1})
        with self.assertRaises(ValueError):
            eval_e2e([{'gold': 'TYPO', 'claim_id': '1'}], ['SUPPORT'], {1})

    def test_decision_rejects_nonfinite_or_invalid_probabilities(self):
        for values in ((float('nan'), .2, .8), (.9, float('nan'), .8),
                       (.9, -.1, 1.1), (.9, .8, .8)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                choose_new(*values)

if __name__=='__main__':unittest.main()
