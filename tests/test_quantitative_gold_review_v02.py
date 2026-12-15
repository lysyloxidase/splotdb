import sys, csv, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'));sys.path.insert(0,str(ROOT/'benchmarks'))
import build_quantitative_gold_review_v02 as b
import splotdb_quantitative_evidence_v03 as q
import summarize_quantitative_gold_review_v02 as s

QUOTAS=dict(recall_quotas={'FLAGGED':2,'CLINICAL_UNFLAGGED':2,'UNKNOWN_UNFLAGGED':1,'OTHER_UNFLAGGED':1},calibration=1,srs_quotas={'P_VALUE':2,'COUNT':2})
RCT={'publication_types':['Randomized Controlled Trial']}
def paper(pmid,text,**kw):return {'pmid':pmid,'title':'T'+pmid,'abstract':text,**kw}

class Base(unittest.TestCase):
    def setUp(self):
        self.d=tempfile.TemporaryDirectory();d=self.dir=Path(self.d.name)
        rows=[paper(str(10+i),f'RESULTS: Of {100+i} patients, HR 0.5{i} (95% CI 0.3-0.8; p=0.01).',**RCT) for i in range(4)]
        rows+=[paper(str(20+i),f'RESULTS: {60+i} participants were randomized; p=0.0{i+1}.',**RCT) for i in range(5)]
        rows+=[paper(str(30+i),f'We studied {40+i} patients with ALS.') for i in range(3)]
        rows+=[paper(str(40+i),'This review summarises mechanisms.',publication_types=['Review']) for i in range(2)]
        self.papers=d/'papers.jsonl';self.papers.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        # Builder decides in-sample status against the frozen development corpus; tests use their own small one.
        dev=d/'dev_corpus.jsonl';dev.write_text(''.join(json.dumps({'pmid':str(900+i),'title':'d','abstract':'d','search_query':'x'})+'\n' for i in range(3)))
        for name,value in (('DEV_CORPUS',dev),('DEV_CORPUS_SHA256',b.sha(dev.read_bytes()))):
            p=patch.object(b,name,value);p.start();self.addCleanup(p.stop)
        q.audit(self.papers,d/'run',created_utc='T')
        self.packet=d/'packet.jsonl';self.html=d/'page.html'
        self.info=b.build(self.papers,d/'run'/'numeric_mentions.jsonl',d/'run'/'summary.json',self.packet,self.html,**QUOTAS)
        self.header,self.items=s.load_packet(self.packet)
    def tearDown(self):self.d.cleanup()
    def by_task(self,t):return [it for o,it in sorted(self.items.items()) if it['task']==t]
    def csv(self,name,recs,reviewer='AB',bom=False,delim=','):
        p=self.dir/name
        with p.open('w',newline='',encoding='utf-8-sig' if bom else 'utf-8') as f:
            w=csv.DictWriter(f,fieldnames=s.REQUIRED+['skip_reason','notes'],delimiter=delim);w.writeheader()
            for r in recs:w.writerow({**{k:'' for k in s.REQUIRED},'reviewer':reviewer,'packet_sha256':self.header['packet_sha256'],'anchored':'0','retracted':'0',**r})
        return p
    def paper_rows(self,it,status='COMPLETED',marks=(),verdict='CORRECT',role='ENROLLED_OR_TOTAL'):
        base={'task':it['task'],'order':str(it['order']),'pmid':it['pmid'],'status':status}
        recs=[{**base,'record_type':'PAPER'}]
        for m in marks:recs.append({**base,'record_type':'MARK',**{k:str(v) for k,v in m.items()}})
        for e in it['extractions']:
            v=verdict(e) if callable(verdict) else verdict
            recs.append({**base,'record_type':'VERDICT','mention_id':e['mention_id'],'kind':e['kind'],'verdict':v,'role':role if e['kind']=='SAMPLE_SIZE_MENTION' else ''})
        return recs
    def blind(self,it,e,kind=None,**kw):
        sec=it['sections'][e['section_index']]['text'];a,z=e['start_in_normalized_section'],e['end_in_normalized_section']
        return {'section_index':e['section_index'],'start':a,'end':z,'quote':sec[a:z],'kind':kind or s.GROUP[e['kind']],**kw}

class BuilderTests(Base):
    def test_design(self):
        self.assertEqual(self.info['recall_papers'],6);self.assertEqual(self.info['calibration'],1);self.assertEqual(self.info['in_sample'],'NONE')
        rs=self.header['recall_strata'];self.assertEqual(rs['FLAGGED'],{'N':4,'n':2});self.assertEqual(rs['OTHER_UNFLAGGED']['N'],2)
        recall={it['pmid'] for it in self.by_task('RECALL')}
        for it in self.by_task('PRECISION'):self.assertNotIn(it['pmid'],recall)
        self.assertEqual(self.header['precision_design']['EFFECT'],{'mode':'CENSUS','N_outside_recall':2,'n':2})
        self.assertIn('Codebook',self.html.read_text());self.assertNotIn('__CODEBOOK_HTML__',self.html.read_text())
    def test_refuses_bad_template_and_leaves_no_files(self):
        bad=self.dir/'t.html';bad.write_text('no placeholders')
        with patch.object(b,'TEMPLATE',bad),self.assertRaises(ValueError):
            b.build(self.papers,self.dir/'run'/'numeric_mentions.jsonl',self.dir/'run'/'summary.json',self.dir/'x.jsonl',self.dir/'x.html',**QUOTAS)
        self.assertFalse((self.dir/'x.jsonl').exists())
        with patch.object(b,'write_atomic',side_effect=[str(self.dir/'tmp1'),OSError('disk')]),self.assertRaises(OSError):
            (self.dir/'tmp1').write_text('x');b.build(self.papers,self.dir/'run'/'numeric_mentions.jsonl',self.dir/'run'/'summary.json',self.dir/'y.jsonl',self.dir/'y.html',**QUOTAS)
        self.assertFalse((self.dir/'tmp1').exists());self.assertFalse((self.dir/'y.jsonl').exists())
    def test_deterministic_and_exclusion(self):
        again=b.build(self.papers,self.dir/'run'/'numeric_mentions.jsonl',self.dir/'run'/'summary.json',self.dir/'p2.jsonl',self.dir/'p2.html',**QUOTAS)
        self.assertEqual(again['packet_sha256'],self.info['packet_sha256'])
        first=self.by_task('RECALL')[0]['pmid']
        ex=b.build(self.papers,self.dir/'run'/'numeric_mentions.jsonl',self.dir/'run'/'summary.json',self.dir/'p3.jsonl',self.dir/'p3.html',frozenset({first}),**QUOTAS)
        h,items=s.load_packet(self.dir/'p3.jsonl');self.assertNotIn(first,{it['pmid'] for it in items.values()});self.assertEqual(h['excluded_pmids'],[first])

class SummarizerTests(Base):
    def complete_all(self,verdict='CORRECT',marks_for=None,stop=None):
        recs=[]
        for k,it in enumerate(self.by_task('RECALL')):
            if stop is not None and k>=stop:break
            marks=marks_for(it) if marks_for else [self.blind(it,e) for e in it['extractions']]
            recs+=self.paper_rows(it,marks=marks,verdict=verdict)
        return recs
    def test_ht_weighting_matches_hand_computation(self):
        # Every extraction correct; one extra blind miss in each FLAGGED paper.
        def marks(it):
            m=[self.blind(it,e) for e in it['extractions']]
            if it['stratum']=='FLAGGED':m.append({'section_index':0,'start':0,'end':2,'quote':it['sections'][0]['text'][:2],'kind':'EFFECT'})
            return m
        r,_,_=s.summarize(self.packet,[self.csv('a.csv',self.complete_all(marks_for=marks))])
        eff=r['reviewers']['AB']['recall']['by_group']['EFFECT']
        # FLAGGED papers each hold 1 found + 1 missed EFFECT mark; only FLAGGED has EFFECT marks, so the HT ratio is 0.5.
        self.assertEqual(eff['correct']['ht_estimate'],0.5);self.assertEqual(eff['blind_marks'],4)
        cnt=r['reviewers']['AB']['recall']['by_group']['COUNT'];self.assertEqual(cnt['correct']['ht_estimate'],1.0)
    def test_unequal_weights_change_pooled_estimate(self):
        # Miss every COUNT mark in the UNKNOWN stratum only: N/n=3 there vs 2 in FLAGGED, so HT < unweighted rate.
        def verdict(it):return lambda e:'WRONG_VALUE_OR_SPAN' if it['stratum']=='UNKNOWN_UNFLAGGED' else 'CORRECT'
        recs=[]
        for it in self.by_task('RECALL'):recs+=self.paper_rows(it,marks=[self.blind(it,e) for e in it['extractions']],verdict=verdict(it))
        r,_,_=s.summarize(self.packet,[self.csv('a.csv',recs)])
        c=r['reviewers']['AB']['recall']['by_group']['COUNT']
        self.assertLess(c['correct']['ht_estimate'],c['correct']['sample_k']/c['blind_marks'])
    def test_prefix_rule_and_skips(self):
        rec=self.by_task('RECALL');recs=self.paper_rows(rec[0])+self.paper_rows(rec[2])+[{'task':'RECALL','order':str(rec[1]['order']),'pmid':rec[1]['pmid'],'status':'SKIPPED','record_type':'PAPER','skip_reason':'x'}]
        recs+=self.paper_rows(rec[4])  # rec[3] not done: rec[4] must be excluded
        r,_,_=s.summarize(self.packet,[self.csv('a.csv',recs)]);x=r['reviewers']['AB']['recall']
        self.assertEqual(x['papers_analysed'],2);self.assertEqual(x['papers_skipped'][0]['reason'],'x');self.assertEqual(x['completed_out_of_order_excluded'],[rec[4]['pmid']])
    def test_one_to_one_matching(self):
        it=self.by_task('RECALL')[0];e=it['extractions'][0]
        twice=[self.blind(it,e),{**self.blind(it,e),'start':e['start_in_normalized_section']+1,'quote':it['sections'][e['section_index']]['text'][e['start_in_normalized_section']+1:e['end_in_normalized_section']]}]
        r,joined,_=s.summarize(self.packet,[self.csv('a.csv',self.paper_rows(it,marks=twice))])
        self.assertEqual(sorted(j['status'] for j in joined),['FOUND_CORRECT','MISSED'])
    def test_unsure_bounds_and_retracted_sensitivity(self):
        it=self.by_task('PRECISION')[0];recs=self.paper_rows(it,verdict=lambda e:'UNSURE')
        rec=self.by_task('RECALL')[0];e=rec['extractions'][0]
        recs+=self.paper_rows(rec,marks=[self.blind(rec,e),{'section_index':0,'start':0,'end':2,'quote':rec['sections'][0]['text'][:2],'kind':'P_VALUE','retracted':'1'}])
        r,_,_=s.summarize(self.packet,[self.csv('a.csv',recs)]);v=r['reviewers']['AB']
        g=s.GROUP[it['extractions'][0]['kind']];p=v['precision'][g]
        self.assertGreaterEqual(p['unsure'],1);self.assertLessEqual(p['precision_unsure_as_wrong'],p['precision_unsure_as_correct'])
        pv=v['recall']['by_group']['P_VALUE'];self.assertEqual(pv['blind_marks'],1);self.assertIsNone(pv['correct_excluding_retracted_marks'])
    def test_census_and_calibration(self):
        recs=[]
        for it in self.by_task('PRECISION')+self.by_task('CALIBRATION'):recs+=self.paper_rows(it)
        r,_,_=s.summarize(self.packet,[self.csv('a.csv',recs)]);eff=r['reviewers']['AB']['precision']['EFFECT']
        self.assertEqual(eff['census_coverage'],'2/4');self.assertEqual(r['reviewers']['AB']['calibration_completed'],1)
    def test_two_reviewers_agreement(self):
        a=self.complete_all();b2=self.complete_all(verdict='WRONG_VALUE_OR_SPAN')
        r,_,dis=s.summarize(self.packet,[self.csv('a.csv',a),self.csv('b.csv',b2,reviewer='CD')])
        self.assertEqual(set(r['reviewers']),{'AB','CD'});ag=r['agreement']['AB|CD']
        self.assertEqual(ag['blind_mark_f1'],1.0);self.assertEqual(ag['verdict_correct_vs_not']['observed'],0.0);self.assertTrue(dis)
        self.assertEqual(r['reviewers']['CD']['recall']['by_group']['COUNT']['correct']['ht_estimate'],0.0)
    def test_input_validation(self):
        rec=self.by_task('RECALL');it=rec[0];other=rec[1]
        mixed=self.paper_rows(it)+[{**r,'reviewer':'ZZ'} for r in self.paper_rows(other)]
        cases={'mixed reviewers':self.csv('m.csv',mixed,reviewer='AB'),
               'foreign mention':self.csv('f.csv',[{**r,'mention_id':other['extractions'][0]['mention_id']} if r['record_type']=='VERDICT' else r for r in self.paper_rows(it)]),
               'conflict':self.csv('c.csv',self.paper_rows(it)+[r|{'verdict':'WRONG_KIND'} for r in self.paper_rows(it) if r['record_type']=='VERDICT']),
               'bad verdict':self.csv('v.csv',self.paper_rows(it,verdict='MAYBE')),
               'bad offsets':self.csv('o.csv',self.paper_rows(it,marks=[{'section_index':0,'start':0,'end':3,'quote':'zzz','kind':'COUNT'}])),
               'empty sha':self.csv('e.csv',[r|{'packet_sha256':''} for r in self.paper_rows(it)])}
        for name,path in cases.items():
            with self.subTest(name),self.assertRaises(ValueError):s.summarize(self.packet,[path])
        with self.assertRaises(ValueError):s.summarize(self.packet,[self.csv('a.csv',self.paper_rows(it)),self.csv('b.csv',self.paper_rows(it))])
    def test_excel_resave(self):
        it=self.by_task('RECALL')[0]
        r,_,_=s.summarize(self.packet,[self.csv('x.csv',self.paper_rows(it,marks=[self.blind(it,it['extractions'][0])]),bom=True,delim=';')])
        self.assertEqual(r['reviewers']['AB']['recall']['papers_analysed'],1)
    def test_bootstrap_is_deterministic(self):
        p=self.csv('a.csv',self.complete_all(verdict=lambda e:'CORRECT' if e['kind']!='P_VALUE' else 'WRONG_KIND'))
        a,_,_=s.summarize(self.packet,[p]);b2,_,_=s.summarize(self.packet,[p])
        self.assertEqual(a['reviewers'],b2['reviewers'])

class RevisionTests(Base):
    def test_interleave_prefix_covers_all_strata(self):
        recall=[(n,f'{n}{i}') for n,q in b.RECALL_QUOTAS.items() for i in range(q)]
        order=[n for n,_ in b.interleave(recall,b.RECALL_QUOTAS)]
        self.assertEqual(len(set(order[:4])),4)
        from collections import Counter
        self.assertTrue(all(v>=2 for v in Counter(order[:8]).values()))
    def test_shortfall_refused_unless_allowed(self):
        big=dict(QUOTAS,recall_quotas={**QUOTAS['recall_quotas'],'FLAGGED':9})
        with self.assertRaises(ValueError):b.build(self.papers,self.dir/'run'/'numeric_mentions.jsonl',self.dir/'run'/'summary.json',self.dir/'s.jsonl',self.dir/'s.html',**big)
        info=b.build(self.papers,self.dir/'run'/'numeric_mentions.jsonl',self.dir/'run'/'summary.json',self.dir/'s.jsonl',self.dir/'s.html',allow_shortfall=True,**big)
        self.assertEqual(s.load_packet(self.dir/'s.jsonl')[0]['shortfalls'],['FLAGGED: N=4 < quota 9'])
    def test_in_sample_by_pmid_overlap_and_frozen_extractor(self):
        rows=b.DEV_CORPUS.read_text().splitlines();ids={json.loads(x)['pmid'] for x in rows}
        self.assertEqual(b.dev_overlap(ids),('FULL',3));self.assertEqual(b.dev_overlap({'900','1'})[0],'PARTIAL');self.assertEqual(b.dev_overlap({'1'}),('NONE',0))
        mixed=self.dir/'mixed.jsonl';mixed.write_text(self.papers.read_text()+json.dumps(paper('900','RESULTS: p=0.2.',**RCT))+'\n')
        q.audit(mixed,self.dir/'run_mixed',created_utc='T')
        with self.assertRaisesRegex(ValueError,'overlap the development corpus'):
            b.build(mixed,self.dir/'run_mixed'/'numeric_mentions.jsonl',self.dir/'run_mixed'/'summary.json',self.dir/'m.jsonl',self.dir/'m.html',**QUOTAS)
        with patch.object(b,'DEV_CORPUS_SHA256','0'*64),self.assertRaisesRegex(ValueError,'frozen hash'):b.dev_overlap({'1'})
        summ=json.loads((self.dir/'run'/'summary.json').read_text());summ['tool']['sha256']='0'*64;(self.dir/'run'/'summary.json').write_text(json.dumps(summ))
        with self.assertRaisesRegex(ValueError,'different extractor'):
            b.build(self.papers,self.dir/'run'/'numeric_mentions.jsonl',self.dir/'run'/'summary.json',self.dir/'f.jsonl',self.dir/'f.html',**QUOTAS)
    def test_tampered_packet_refused(self):
        lines=self.packet.read_text().splitlines();h=json.loads(lines[0]);h['recall_strata']['FLAGGED']['N']=3400
        bad=self.dir/'bad.jsonl';bad.write_text('\n'.join([json.dumps(h)]+lines[1:])+'\n')
        with self.assertRaises(ValueError):s.load_packet(bad)
    def per(self,spec):
        from collections import Counter, defaultdict
        out=[]
        for stratum,k,n in spec:
            c=defaultdict(Counter);c['COUNT']['correct']=k;c['COUNT']['n']=n;out.append((stratum,c))
        return out
    def test_recall_interval_rules(self):
        strata={'A':{'N':10,'n':3},'B':{'N':20,'n':2}}
        est,ci,why=s.ht_interval(self.per([('A',1,2),('A',2,2)]),strata,'correct','n','COUNT')
        self.assertIsNone(est);self.assertIn('B',why)
        est,ci,why=s.ht_interval(self.per([('A',1,2),('A',2,2),('B',1,1)]),strata,'correct','n','COUNT')
        self.assertIsNotNone(est);self.assertIsNone(ci);self.assertIn('fewer than 2',why)
        p=self.per([('A',1,2),('A',2,2),('A',0,1),('B',1,1),('B',2,3)])
        est,ci,why=s.ht_interval(p,strata,'correct','n','COUNT')
        self.assertIsNone(why);self.assertTrue(0<ci[0]<est<ci[1]<1)
        # Hand check of the linearised variance: R=Y/X, e=y-Rx, V=sum N^2(1-n/N)s_e^2/n / X^2.
        Y=10/3*3+20/2*3;X=10/3*5+20/2*4;R=Y/X;self.assertAlmostEqual(est,R)
        import math,statistics
        V=sum(N*N*(1-n/N)*statistics.variance(e)/n for N,n,e in ((10,3,[1-R*2,2-R*2,0-R]),(20,2,[1-R,2-3*R])))
        se=math.sqrt(V)/X;h=s.t975(3)*se/(R*(1-R));lo=1/(1+math.exp(-(math.log(R/(1-R))-h)))
        self.assertAlmostEqual(ci[0],round(lo,4),places=4)
    def test_cluster_wilson(self):
        clustered={'a':(5,5),'b':(0,5),'c':(5,5),'d':(0,5)};flat={'a':(3,5),'b':(2,5),'c':(3,5),'d':(2,5)}
        (ci1,d1),(ci2,d2)=s.cluster_wilson(clustered),s.cluster_wilson(flat)
        self.assertGreater(d1,d2);self.assertGreater(ci1[1]-ci1[0],ci2[1]-ci2[0])
        fpc,_=s.cluster_wilson(flat,N=25);self.assertLess(fpc[1]-fpc[0],ci2[1]-ci2[0])
    def test_maximum_matching(self):
        ex=[{'mention_id':'e1','kind':'P_VALUE','section_index':0,'start_in_normalized_section':0,'end_in_normalized_section':10},
            {'mention_id':'e2','kind':'P_VALUE','section_index':0,'start_in_normalized_section':12,'end_in_normalized_section':20}]
        marks=[{'section_index':0,'start':0,'end':20,'kind':'P_VALUE'},{'section_index':0,'start':2,'end':8,'kind':'P_VALUE'}]
        m=s.match(marks,ex);self.assertEqual(len(m),2);self.assertEqual(m[1][0],'e1');self.assertEqual(m[0][0],'e2')
    def test_csv_robustness(self):
        it=self.by_task('RECALL')[0];recs=self.paper_rows(it)
        recs[0]['notes']="line\u2028break; and 'quote"
        p=self.csv('u.csv',recs);r,_,_=s.summarize(self.packet,[p]);self.assertIsNone(r['reviewers']['AB']['input_warning'])
        # 'ŁŚ' in cp1250 is deliberate test data: a CSV re-saved by Excel in a Polish locale.
        cp=self.dir/'cp.csv';cp.write_bytes(self.csv('plain.csv',self.paper_rows(it)).read_text(encoding='utf-8').replace('AB','ŁŚ').encode('cp1250'))
        r,_,_=s.summarize(self.packet,[cp]);self.assertIn('cp1250',r['reviewers']['ŁŚ']['input_warning'])
        extra=self.dir/'x.csv';text=p.read_text().splitlines();text[2]=text[2]+',EXTRA';extra.write_text('\n'.join(text)+'\n')
        with self.assertRaisesRegex(ValueError,'line 3'):s.summarize(self.packet,[extra])
        self.assertEqual(s.unneutralize("''-x"),"'-x");self.assertEqual(s.unneutralize("'-x"),'-x')
    def test_agreement_spans_roles_calibration(self):
        it=self.by_task('RECALL')[0];cal=self.by_task('CALIBRATION')[0];e=next(x for x in it['extractions'] if x['kind']=='SAMPLE_SIZE_MENTION')
        m1=self.blind(it,e,role='ENROLLED_OR_TOTAL');m2=dict(self.blind(it,e,role='ARM_OR_CONTROL_GROUP'));m2['start']=str(int(m2['start'])+1);m2['quote']=it['sections'][e['section_index']]['text'][int(m2['start']):int(m2['end'])]
        a=self.paper_rows(it,marks=[m1])+self.paper_rows(cal,verdict='CORRECT')
        b2=self.paper_rows(it,marks=[m2],role='SUBGROUP')+self.paper_rows(cal,verdict='WRONG_KIND')
        r,_,dis=s.summarize(self.packet,[self.csv('a.csv',a),self.csv('b.csv',b2,reviewer='CD')]);ag=r['agreement']['AB|CD']
        self.assertEqual(ag['exact_span_agreement'],0.0);self.assertEqual(ag['role_on_blind_count_marks']['n'],1)
        fields={d['field'] for d in dis};self.assertTrue({'span','mark_role','role','verdict'}<=fields)
        self.assertEqual(ag['calibration']['shared_completed_papers'],1);self.assertTrue(any(d['task']=='CALIBRATION' for d in dis))
        self.assertIn('note',ag['verdict_5_categories'] or {'note':''})
    def test_role_metrics_use_precision_srs_only(self):
        it=self.by_task('RECALL')[0];r,_,_=s.summarize(self.packet,[self.csv('a.csv',self.paper_rows(it))])
        self.assertEqual(r['reviewers']['AB']['count_roles']['accuracy_all']['n'],0)
        pr=[x for x in self.by_task('PRECISION') if any(e['kind']=='SAMPLE_SIZE_MENTION' for e in x['extractions'])]
        r,_,_=s.summarize(self.packet,[self.csv('b.csv',[row for x in pr for row in self.paper_rows(x)])])
        self.assertGreater(r['reviewers']['AB']['count_roles']['accuracy_all']['n'],0)

if __name__=='__main__':unittest.main()
