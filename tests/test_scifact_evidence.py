import unittest
from benchmarks.benchmark_scifact_evidence import prepare_pairs, classification_metrics

class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.docs = {
            '12': {'doc_id': 12, 'title': 'Trial', 'abstract': [
                'Treatment reduced symptoms.', 'Results were statistically significant.']},
            '15': {'doc_id': 15, 'title': 'Other', 'abstract': ['This study is unrelated.']},
            '16': {'doc_id': 16, 'title': 'Contra', 'abstract': ['Treatment did not reduce symptoms.']},
        }
        self.claims = [{
            'id': 1, 'claim': 'Treatment reduces symptoms',
            'evidence': {'12': [{'label': 'SUPPORT', 'sentences': [0, 1]}],
                         '16': [{'label': 'CONTRADICT', 'sentences': [0]}]},
            'cited_doc_ids': [12, 15, 16],
        }]

    def test_abstract_includes_three_labels(self):
        pairs, skipped = prepare_pairs(self.claims, self.docs, 'abstract')
        self.assertFalse(skipped)
        self.assertEqual({x['gold'] for x in pairs}, {'SUPPORT', 'REFUTE', 'INSUFFICIENT_EVIDENCE'})
        self.assertEqual(len(pairs), 3)

    def test_rationale_only_annotated(self):
        pairs, skipped = prepare_pairs(self.claims, self.docs, 'rationale')
        self.assertEqual(len(pairs), 2)
        self.assertEqual({x['gold'] for x in pairs}, {'SUPPORT', 'REFUTE'})
        self.assertTrue(all(x['evidence_sentence_ids'] for x in pairs))

    def test_no_nei_from_uncited_docs(self):
        claims = [{**self.claims[0], 'cited_doc_ids': [12, 16]}]
        pairs, _ = prepare_pairs(claims, self.docs, 'abstract')
        self.assertTrue(all(x['gold'] != 'INSUFFICIENT_EVIDENCE' for x in pairs))

    def test_wrong_indices_do_not_get_nei(self):
        claims = [{**self.claims[0], 'evidence': {'12': [{'label': 'SUPPORT', 'sentences': [100]}]}}]
        pairs, skipped = prepare_pairs(claims, self.docs, 'abstract')
        self.assertEqual(skipped['invalid_sentence_indices'], 1)
        self.assertTrue(all(x['doc_id'] != '12' for x in pairs))

    def test_metrics(self):
        m = classification_metrics(['SUPPORT','REFUTE','INSUFFICIENT_EVIDENCE'], ['SUPPORT','SUPPORT','INSUFFICIENT_EVIDENCE'])
        self.assertAlmostEqual(m['accuracy'], 2/3)
        self.assertEqual(m['confusion']['REFUTE']['SUPPORT'], 1)

if __name__ == '__main__':
    unittest.main()
