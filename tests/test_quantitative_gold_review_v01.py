import sys, csv, json, re, tempfile, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'));sys.path.insert(0,str(ROOT/'benchmarks'))
import build_quantitative_gold_review_v01 as b
import splotdb_quantitative_evidence_v03 as q
import summarize_quantitative_gold_review_v01 as s

FIELDS=['record_type','pmid','stratum','section_index','start','end','quote','kind','mention_id','verdict','role','anchored','revealed','completed','notes','reviewer','packet_mentions_sha256']
def paper(pmid,text,**kw):return {'pmid':pmid,'title':'T'+pmid,'abstract':text,**kw}

class Tests(unittest.TestCase):
    def setUp(self):
        self.d=tempfile.TemporaryDirectory();d=Path(self.d.name)
        self.papers=d/'papers.jsonl'
        rows=[paper(str(i),f'RESULTS: Of {100+i} patients, HR 0.5 (95% CI 0.3-0.8; p=0.01).',publication_types=['Randomized Controlled Trial']) for i in range(1,6)]
        rows+=[paper(str(i),'Mice were studied. p=0.2') for i in range(6,9)]
        self.papers.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        q.audit(self.papers,d/'run',created_utc='T')
        self.packet=d/'packet.jsonl';self.html=d/'review.html'
        self.info=b.build(self.papers,d/'run'/'numeric_mentions.jsonl',d/'run'/'summary.json',self.packet,self.html)
        self.items=[json.loads(x) for x in self.packet.read_text().splitlines()]
    def tearDown(self):self.d.cleanup()
    def write(self,recs):
        p=Path(self.d.name)/'ann.csv'
        with p.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader()
            for r in recs:w.writerow({'packet_mentions_sha256':self.items[0]['mentions_sha256'],'anchored':'0','completed':'1','revealed':'1',**r})
        return p

    def test_sample_is_deterministic_and_extraction_independent(self):
        ps=[paper(str(i),'x') for i in range(1,40)]
        a=[p['pmid'] for _,_,p in b.sample(ps)];self.assertEqual(a,[p['pmid'] for _,_,p in b.sample(list(reversed(ps)))])
        self.assertEqual(len(a),6)  # all 39 papers fall in UNKNOWN_DESIGN, capped at its quota
    def test_html_embeds_parseable_packet(self):
        h=self.html.read_text();self.assertNotIn('__PACKET_JSON__',h)
        data=json.loads(re.search(r'<script type="application/json" id="packet">(.*?)</script>',h,re.S).group(1).replace('<\\/','</'))
        self.assertEqual(len(data['items']),self.info['items'])
        self.assertTrue(all('count_role_hint' in e for i in data['items'] for e in i['extractions']))
    def test_refuses_mismatched_inputs_and_overwrite(self):
        d=Path(self.d.name)
        with self.assertRaises(FileExistsError):b.build(self.papers,d/'run'/'numeric_mentions.jsonl',d/'run'/'summary.json',self.packet,d/'x.html')
        other=d/'other.jsonl';other.write_text(self.papers.read_text()+json.dumps(paper('99','p=0.3'))+'\n')
        with self.assertRaises(ValueError):b.build(other,d/'run'/'numeric_mentions.jsonl',d/'run'/'summary.json',d/'p2.jsonl',d/'p2.html')
    def test_precision_and_blind_recall(self):
        it=next(i for i in self.items if i['extractions'] and any(e['kind']=='EFFECT_ESTIMATE' for e in i['extractions']))
        ex={e['kind']:e for e in it['extractions']};hr=ex['EFFECT_ESTIMATE'];sec=it['sections'][hr['section_index']]['text']
        recs=[{'record_type':'PAPER','pmid':it['pmid']}]
        recs.append({'record_type':'MARK','pmid':it['pmid'],'section_index':hr['section_index'],'start':hr['start_in_normalized_section'],'end':hr['end_in_normalized_section'],'quote':hr['raw'],'kind':'EFFECT'})
        recs.append({'record_type':'MARK','pmid':it['pmid'],'section_index':0,'start':0,'end':2,'quote':it['sections'][0]['text'][:2],'kind':'P_VALUE'})
        recs.append({'record_type':'MARK','pmid':it['pmid'],'section_index':0,'start':0,'end':2,'quote':it['sections'][0]['text'][:2],'kind':'INTERVAL','anchored':'1'})
        for e in it['extractions']:
            recs.append({'record_type':'VERDICT','pmid':it['pmid'],'mention_id':e['mention_id'],'kind':e['kind'],'verdict':'WRONG_VALUE_OR_SPAN' if e['kind']=='P_VALUE' else 'CORRECT',
                         'role':'ENROLLED_OR_TOTAL' if e['kind']=='SAMPLE_SIZE_MENTION' else '','quote':e['raw']})
        r,joined=s.summarize(self.packet,self.write(recs))
        self.assertEqual(r['papers_completed'],1);self.assertEqual(r['precision']['P_VALUE']['rate'],0.0);self.assertEqual(r['precision']['EFFECT']['rate'],1.0)
        self.assertEqual(r['blind_recall_correct']['EFFECT']['k'],1);self.assertEqual(r['blind_recall_correct']['P_VALUE']['k'],0)
        self.assertEqual(r['anchored_additional_misses']['INTERVAL'],1);self.assertIsNone(r['blind_recall_correct']['INTERVAL'])
        self.assertEqual(r['reviewer_blind_coverage_of_correct_extractions']['INTERVAL']['k'],0)
    def test_incomplete_papers_excluded(self):
        it=self.items[0];e=it['extractions'][0]
        r,_=s.summarize(self.packet,self.write([{'record_type':'PAPER','pmid':it['pmid'],'completed':'0'},{'record_type':'VERDICT','pmid':it['pmid'],'mention_id':e['mention_id'],'verdict':'CORRECT','completed':'0'}]))
        self.assertEqual(r['papers_completed'],0);self.assertIsNone(r['precision']['P_VALUE'])
    def test_rejects_bad_offsets_and_foreign_packet(self):
        it=self.items[0]
        with self.assertRaises(ValueError):s.summarize(self.packet,self.write([{'record_type':'MARK','pmid':it['pmid'],'section_index':0,'start':0,'end':3,'quote':'zzz','kind':'COUNT'}]))
        with self.assertRaises(ValueError):s.summarize(self.packet,self.write([{'record_type':'PAPER','pmid':it['pmid'],'packet_mentions_sha256':'0'*64}]))
    def test_unneutralize_and_wilson(self):
        self.assertEqual(s.unneutralize("'-0.5 to 1"),'-0.5 to 1');self.assertEqual(s.unneutralize("'abc"),"'abc")
        w=s.wilson(9,10);self.assertTrue(w['ci95'][0]<0.9<w['ci95'][1]);self.assertIsNone(s.wilson(0,0))

if __name__=='__main__':unittest.main()
