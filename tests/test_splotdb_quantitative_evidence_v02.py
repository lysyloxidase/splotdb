import sys, tempfile, json, unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import splotdb_quantitative_evidence_v02 as q

def paper(text,pmid='1',**kw):
    return {'pmid':pmid,'title':'Example','abstract':text,**kw}

class QuantTests(unittest.TestCase):
    def test_trial(self):
        rows=q.extract(paper('FINDINGS: The least-squares mean difference between groups was 2·49 (SE 0·76, 95% CI 0·99-3·98; p=0·0013) in favour of treatment.'))
        d={r['kind']:r for r in rows}
        self.assertEqual(d['EFFECT_ESTIMATE']['parsed']['value'],2.49)
        self.assertEqual(d['CONFIDENCE_INTERVAL']['parsed']['second_bound'],3.98)
        self.assertEqual(d['P_VALUE']['parsed']['value'],.0013)
        self.assertTrue(all(r['scope']=='RESULTS_SECTION' and r['endpoint_link']=='NOT_VERIFIED' for r in rows))
    def test_negative_bounds(self):
        r=q.extract(paper('RESULTS: 95% CI −0.69 to −1.07; P = .37.'))
        self.assertEqual(r[0]['parsed']['second_bound'],-1.07)
        self.assertTrue(r[0]['flags']);self.assertEqual(r[1]['parsed']['value'],.37)
    def test_p_inequality(self):
        r=q.extract(paper('p<0.001; p ≤ .05; p=2; p=1e-5.'))
        self.assertEqual([x['parsed']['value'] for x in r],[.001,.05,.00001])
        self.assertEqual(r[0]['parsed']['operator'],'<')
    def test_ordinary_or(self):
        self.assertEqual(q.extract(paper('1 or 2 options.')),[])
    def test_counts_not_total(self):
        r=q.extract(paper('METHODS: 1,000 patients; n=44.'))
        self.assertEqual([x['parsed']['count'] for x in r],[1000,44])
        self.assertEqual(r[0]['scope'],'OTHER_OR_UNKNOWN_SECTION')
    def test_native_section(self):
        r=q.extract(paper('ignored',abstract_sections=[{'label':'','text':'p=0.1'}]))
        self.assertEqual(r[0]['section'],'UNSTRUCTURED')
    def test_nonfinite(self):
        self.assertEqual(q.extract(paper('mean difference 1e999; 95% CI 1e999 to 2; p=1e999')),[])
    def test_provenance(self):
        s='Effect p=0.02 in sample.';r=q.extract(paper(s))[0]
        self.assertEqual(s[r['start_in_normalized_section']:r['end_in_normalized_section']],r['raw'])
    def test_missing_regression(self):
        self.assertTrue(all(x['status']=='MISSING_IN_CORPUS' for x in q.regression([])))
    def test_live_flags(self):
        p=paper('METHODS: This was a cohort study. CONCLUSIONS: This cohort study found treatment was not associated with any disease-modifying benefit.','35006266',publication_types=['randomized controlled trial'])
        r={'results':[{'pmid':'35006266','prediction':'SUPPORT','clinical_evidence_v02':{'design':'OBSERVATIONAL_STUDY','abstract_outcome_status':'NO_DEMONSTRATED_BENEFIT','flags':['POSSIBLE_MODEL_SUPPORT_OUTCOME_MISMATCH']}}]}
        x=q.regression([p],r)[1];self.assertEqual(x['live_mismatch_check'],'PASS');self.assertEqual(x['status'],'PASS')
    def test_audit_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'papers.jsonl';p.write_text(json.dumps(paper('RESULTS: p=.05'))+'\n');o=Path(d)/'out';before=p.read_bytes()
            s=q.audit(p,o);self.assertEqual(s['papers_with_numeric_mentions'],1);self.assertEqual(before,p.read_bytes());self.assertTrue((o/'numeric_mentions.csv').is_file())
            with self.assertRaises(FileExistsError):q.audit(p,o)
    def test_mock_live_audit(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'papers.jsonl';p.write_text(json.dumps(paper('RESULTS: p=.05'))+'\n');o=Path(d)/'out'
            with patch.object(q,'query_local',return_value={'results':[]}):q.audit(p,o,True)
            self.assertTrue((o/'live_query.json').exists())

    def test_protein_identifier(self):
        self.assertEqual(q.extract(paper("Mutant TDP-43 mice showed an effect.")),[])
    def test_trial_identifier(self):
        self.assertEqual(q.extract(paper("Study 16 participants may have benefited.")),[])
        self.assertEqual(q.extract(paper("All trial 19 participants were assessed.")),[])
    def test_library_count(self):
        r=q.extract(paper("Natural compound library (n = 9555)."))[0]
        self.assertEqual(r["kind"],"NON_PARTICIPANT_COUNT")
        self.assertEqual(r["parsed"]["count"],9555)
    def test_old_p_inequality(self):
        rows=q.extract(paper("p< or =0.001"))
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["kind"],"P_VALUE")
        self.assertEqual(rows[0]["parsed"]["operator"],"<=")
    def test_expanded_abbreviations(self):
        rows=q.extract(paper("odds ratio [OR] = 0.32, 95% confidence interval [CI], 0.14-0.74; p = 0.008"))
        self.assertEqual([r["kind"] for r in rows],["EFFECT_ESTIMATE","CONFIDENCE_INTERVAL","P_VALUE"])
    def test_real_count_preserved(self):
        rows=q.extract(paper("Study included 43 mice and 16 participants."))
        self.assertEqual([r["parsed"]["count"] for r in rows],[43,16])
    def test_unknown_count_flagged(self):
        r=q.extract(paper("n = 23"))[0]
        self.assertIn("COUNT_ENTITY_UNVERIFIED",r["flags"])
    def test_live_error_does_not_block_audit(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'papers.jsonl';p.write_text(json.dumps(paper('RESULTS: p=.05'))+'\n');o=Path(d)/'out'
            with patch.object(q,'query_local',side_effect=q.URLError("connection refused")):
                s=q.audit(p,o,True)
            self.assertEqual(s["live_check_status"],"FAILED_OFFLINE_EXTRACTION_CONTINUED")
            self.assertTrue((o/'numeric_mentions.csv').exists())
            self.assertFalse((o/'live_query.json').exists())
