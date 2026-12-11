import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

PATH=Path(__file__).resolve().parents[1]/'tools'/'build_evidence_view_v01.py'
spec=importlib.util.spec_from_file_location('evidence_view_v01',PATH)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def source(status='EXPLICIT_EVIDENCE', reference='REFUTE', bench='REFUTE', pred='SUPPORT'):
 return {
  'claim_id':'100','doc_id':'12','source_annotation_status':status,'source_verified':'YES',
  'official_benchmark_label':bench,'semantic_reference_label':reference,
  'is_semantically_judged':'YES' if status=='EXPLICIT_EVIDENCE' else 'NO',
  'old_selected':'REFUTE','new_selected':pred,'new_uncertain':'UNCERTAIN',
  'p_evidence_uncalibrated':'0.91','evidence_score_type':'UNCALIBRATED_MODEL_SCORE',
  'claim':'Testowe twierdzenie','title':'Tytuł badania','abstract':'Pełny abstrakt','selected_text':'Zdanie dowodowe','selected_sentence_ids':'[1,2]'
 }


class ViewTests(unittest.TestCase):
 def test_explicit_source_kept(self):
  r=m.validate_and_map([source()])[0]
  self.assertEqual(r['semantic_reference_label'],'REFUTE')
  self.assertEqual(r['review_priority'],'EXPLICIT_REFUTE_AS_SUPPORT')
  self.assertEqual(r['claim_truth_status'],'NOT_ESTABLISHED_BY_THIS_REPORT')
 def test_unannotated_not_fabricated_nei(self):
  r=m.validate_and_map([source(status='CITED_NO_EVIDENCE_ANNOTATION', reference='NOT_ANNOTATED', bench='INSUFFICIENT_EVIDENCE')])[0]
  self.assertEqual(r['semantic_reference_label'],'NOT_ANNOTATED')
  self.assertFalse(r['reference_is_judged'])
  self.assertEqual(r['official_benchmark_label'],'INSUFFICIENT_EVIDENCE')
 def test_unannotated_support_queued_not_fp(self):
  r=m.validate_and_map([source(status='CITED_NO_EVIDENCE_ANNOTATION', reference='NOT_ANNOTATED', bench='INSUFFICIENT_EVIDENCE')])[0]
  self.assertEqual(r['review_priority'],'UNANNOTATED_SUPPORT_PREDICTION')
 def test_invalid_unannotated_nei_rejected(self):
  with self.assertRaises(ValueError):m.validate_and_map([source(status='CITED_NO_EVIDENCE_ANNOTATION', reference='REFUTE', bench='INSUFFICIENT_EVIDENCE')])
 def test_invalid_source_provenance_rejected(self):
  r=source();r['source_verified']='NO'
  with self.assertRaises(ValueError):m.validate_and_map([r])
 def test_duplicate_rejected(self):
  with self.assertRaises(ValueError):m.validate_and_map([source(),source()])
 def test_untrusted_html_cannot_close_embedded_script(self):
  r=m.validate_and_map([source()]);r[0]['claim']='</script><img src=x onerror=alert(1)>'
  s=m.generate_html(r,m.summarize(r,'x'))
  self.assertEqual(s.count('</script>'),2)
  self.assertNotIn('</script><img',s)
  self.assertIn('\\u003c/script\\u003e',s)
 def test_counts(self):
  a=source();b=source(status='CITED_NO_EVIDENCE_ANNOTATION',reference='NOT_ANNOTATED',bench='INSUFFICIENT_EVIDENCE');b['doc_id']='13'
  rr=m.validate_and_map([a,b]);s=m.summarize(rr,'hash')
  self.assertEqual(s['explicit_source_annotations'],1)
  self.assertEqual(s['cited_without_evidence_annotation'],1)
  self.assertEqual(s['unannotated_predicted_support_new_selected'],1)
 def test_end_to_end_file(self):
  import csv
  with tempfile.TemporaryDirectory() as d:
   d=Path(d);csvfile=d/'in.csv'
   with csvfile.open('w',newline='',encoding='utf-8') as f:
    r=csv.DictWriter(f,fieldnames=list(source().keys()));r.writeheader();r.writerow(source())
   summ=m.run(csvfile,d/'out')
   self.assertEqual(summ['total_pairs'],1)
   self.assertEqual(len((d/'out'/'evidence_records.jsonl').read_text().splitlines()),1)
   self.assertIn('SplotDB', (d/'out'/'evidence_view.html').read_text())
 def test_score_nan_rejected(self):
  r=source();r['p_evidence_uncalibrated']='nan'
  with self.assertRaises(ValueError):m.validate_and_map([r])

if __name__=='__main__':unittest.main()
