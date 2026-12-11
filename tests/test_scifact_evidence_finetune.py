import importlib.util
import unittest
from pathlib import Path

P = Path(__file__).resolve().parents[1] / 'benchmarks' / 'train_scifact_evidence_finetune.py'
spec = importlib.util.spec_from_file_location('scifact_finetune', P)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class TestData(unittest.TestCase):
    def setUp(self):
        self.corpus = [
            {'doc_id': 1, 'abstract': ['Results show no benefit.', 'The trial was negative.']},
            {'doc_id': 2, 'abstract': ['A new result supports the claim.']},
            {'doc_id': 3, 'abstract': ['No useful data is described.']},
        ]
        self.claims = [
            {'id': 0, 'claim': 'Biomaterials have inductive properties.', 'evidence': {}, 'cited_doc_ids': [3]},
            {'id': 1, 'claim': 'The treatment is beneficial.',
             'evidence': {'1': [{'label': 'CONTRADICT', 'sentences': [0]}],
                            '2': [{'label': 'SUPPORT', 'sentences': [0]}]},
             'cited_doc_ids': [1, 2, 3]},
        ]

    def test_empty_evidence_cited_becomes_scifact_neutral(self):
        out, audit = m.make_examples(self.claims, self.corpus)
        key = {(r['claim_id'], r['doc_id']): r['label'] for r in out}
        self.assertEqual(key[(0, '3')], 'INSUFFICIENT_EVIDENCE')
        self.assertEqual(key[(1, '1')], 'REFUTE')
        self.assertEqual(key[(1, '2')], 'SUPPORT')
        self.assertEqual(key[(1, '3')], 'INSUFFICIENT_EVIDENCE')
        self.assertEqual(audit['examples_total'], 4)

    def test_conflict_is_skipped(self):
        data = [{'id': 2, 'claim': 'Something', 'evidence': {'1': [
            {'label': 'SUPPORT', 'sentences': [0]},
            {'label': 'CONTRADICT', 'sentences': [1]}]}, 'cited_doc_ids': [1]}]
        out, audit = m.make_examples(data, self.corpus)
        self.assertEqual(len(out), 0)
        self.assertEqual(audit['conflicting_or_unknown_evidence'], 1)

    def test_non_cited_gold_document_is_included(self):
        data = [{'id': 2, 'claim': 'Something', 'evidence': {'2': [
            {'label': 'SUPPORT', 'sentences': [0]}]}, 'cited_doc_ids': [1]}]
        out, _ = m.make_examples(data, self.corpus)
        self.assertEqual({r['label'] for r in out}, {'SUPPORT', 'INSUFFICIENT_EVIDENCE'})

    def test_grouped_split_disjoint(self):
        examples = [{'claim_id': i, 'label': 'SUPPORT'} for i in range(20) for _ in range(3)]
        train, val = m.split_by_claim(examples, .2, 42)
        self.assertFalse({x['claim_id'] for x in train} & {x['claim_id'] for x in val})
        self.assertEqual(len(train) + len(val), 60)

    def test_metrics(self):
        result = m.metrics([0, 1, 2], [0, 1, 2])
        self.assertEqual(result['macro_f1'], 1.0)
        self.assertEqual(result['accuracy'], 1.0)

if __name__ == '__main__':
    unittest.main()
