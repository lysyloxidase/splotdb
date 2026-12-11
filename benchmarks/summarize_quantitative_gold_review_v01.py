#!/usr/bin/env python3
"""Summarize a manual gold review of Quantitative Evidence v0.3: precision (phase B verdicts) and blind recall (phase A marks)."""
from __future__ import annotations
import argparse, csv, json, math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

GROUP={'P_VALUE':'P_VALUE','CONFIDENCE_INTERVAL':'INTERVAL','CREDIBLE_INTERVAL':'INTERVAL','EFFECT_ESTIMATE':'EFFECT',
       'ASSOCIATION_ESTIMATE':'ASSOCIATION','SAMPLE_SIZE_MENTION':'COUNT','ANIMAL_COUNT':'COUNT','NON_PARTICIPANT_COUNT':'COUNT'}
GROUPS=['P_VALUE','INTERVAL','EFFECT','ASSOCIATION','COUNT']
CONFIG=set(GROUPS)

def wilson(k,n,z=1.96):
    if not n:return None
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return {'k':k,'n':n,'rate':round(p,4),'ci95':[round((c-h)/d,4),round((c+h)/d,4)]}

def unneutralize(v):
    # The review page prefixes "'" to spreadsheet-formula-like cells; undo it for exact quotes.
    return v[1:] if v.startswith("'") and v[1:2] in ('=','+','-','@','\t','\r') else v

def load(packet_path,annotations_path):
    items={}
    for line in packet_path.read_text(encoding='utf-8').splitlines():
        r=json.loads(line);items[r['pmid']]=r
    with annotations_path.open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    shas={r['packet_mentions_sha256'] for r in rows}-{''}
    expected={i['mentions_sha256'] for i in items.values()}
    if shas-expected:raise ValueError('Annotations were made on a different packet')
    for r in rows:
        r['quote']=unneutralize(r['quote'])
        if r['pmid'] not in items:raise ValueError('Unknown PMID in annotations: '+r['pmid'])
        if r['record_type']=='MARK':
            if r['kind'] not in CONFIG:raise ValueError('Unknown mark kind: '+r['kind'])
            sec=items[r['pmid']]['sections'][int(r['section_index'])]['text']
            if sec[int(r['start']):int(r['end'])]!=r['quote']:raise ValueError('Mark offsets do not match source: '+r['pmid'])
    return items,rows

def summarize(packet_path,annotations_path):
    items,rows=load(packet_path,annotations_path)
    completed={r['pmid'] for r in rows if r['record_type']=='PAPER' and r['completed']=='1'}
    marks=defaultdict(list); verdicts={}
    for r in rows:
        if r['pmid'] not in completed:continue
        if r['record_type']=='MARK':marks[r['pmid']].append(r)
        elif r['record_type']=='VERDICT':verdicts[r['mention_id']]=r
    prec=defaultdict(Counter); rec=defaultdict(Counter); reviewer_blind=defaultdict(Counter); roles=Counter(); total=Counter()
    joined=[]; errors=[]
    for pmid in sorted(completed,key=lambda p:items[p]['order']):
        it=items[pmid]; ex=it['extractions']
        for e in ex:
            g=GROUP[e['kind']]; v=verdicts.get(e['mention_id'],{}).get('verdict','')
            if v and v!='UNSURE':
                prec[g]['n']+=1; prec[g]['k']+=v=='CORRECT'; prec[(g,it['stratum'])]['n']+=1; prec[(g,it['stratum'])]['k']+=v=='CORRECT'
                if v!='CORRECT':errors.append({'pmid':pmid,'mention_id':e['mention_id'],'raw':e['raw'],'verdict':v})
            role=verdicts.get(e['mention_id'],{}).get('role','')
            if g=='COUNT' and role:
                hint='ANIMAL' if e['count_role_hint']=='POSSIBLE_ANIMAL' else e['count_role_hint']
                roles['n']+=1; roles['k']+=hint==role
                total['hint']+=hint=='ENROLLED_OR_TOTAL'; total['gold']+=role=='ENROLLED_OR_TOTAL'; total['both']+=hint==role=='ENROLLED_OR_TOTAL'
            # Correct extractions the reviewer did not mark blind measure reviewer recall, not tool recall.
            if v=='CORRECT':
                hit=any(m['anchored']=='0' and m['kind']==g and int(m['section_index'])==e['section_index'] and int(m['start'])<e['end_in_normalized_section'] and e['start_in_normalized_section']<int(m['end']) for m in marks[pmid])
                reviewer_blind[g]['n']+=1; reviewer_blind[g]['k']+=hit
        for m in marks[pmid]:
            g=m['kind']; a,b,i=int(m['start']),int(m['end']),int(m['section_index'])
            over=[e for e in ex if e['section_index']==i and e['start_in_normalized_section']<b and a<e['end_in_normalized_section']]
            same=[e for e in over if GROUP[e['kind']]==g]
            correct=[e for e in same if verdicts.get(e['mention_id'],{}).get('verdict')=='CORRECT']
            status='FOUND_CORRECT' if correct else 'FOUND_NOT_CORRECT' if same else 'FOUND_OTHER_KIND' if over else 'MISSED'
            joined.append({'pmid':pmid,'stratum':it['stratum'],'section_index':i,'start':a,'end':b,'quote':m['quote'],'kind':g,
                           'anchored':m['anchored'],'status':status,'matched_mention_ids':' '.join(e['mention_id'] for e in over)})
            if m['anchored']=='1':rec[g]['anchored_additional_misses']+=status=='MISSED';continue
            for key in (g,(g,it['stratum'])):
                rec[key]['n']+=1; rec[key]['found']+=status in ('FOUND_CORRECT','FOUND_NOT_CORRECT'); rec[key]['correct']+=status=='FOUND_CORRECT'
    by=lambda c,g,s=None:c[(g,s)] if s else c[g]
    strata=sorted({i['stratum'] for i in items.values()})
    report={'version':'v0.1','packet':str(packet_path),'annotations':str(annotations_path),
            'papers_in_packet':len(items),'papers_completed':len(completed),
            'completed_by_stratum':dict(Counter(items[p]['stratum'] for p in completed)),
            'reviewers':sorted({r['reviewer'] for r in rows if r['reviewer']}),
            'precision':{g:wilson(prec[g]['k'],prec[g]['n']) for g in GROUPS},
            'blind_recall_found':{g:wilson(rec[g]['found'],rec[g]['n']) for g in GROUPS},
            'blind_recall_correct':{g:wilson(rec[g]['correct'],rec[g]['n']) for g in GROUPS},
            'by_stratum':{s:{'precision':{g:wilson(by(prec,g,s)['k'],by(prec,g,s)['n']) for g in GROUPS},
                             'blind_recall_correct':{g:wilson(by(rec,g,s)['correct'],by(rec,g,s)['n']) for g in GROUPS}} for s in strata},
            'anchored_additional_misses':{g:rec[g]['anchored_additional_misses'] for g in GROUPS},
            'reviewer_blind_coverage_of_correct_extractions':{g:wilson(reviewer_blind[g]['k'],reviewer_blind[g]['n']) for g in GROUPS},
            'count_role_hint_accuracy':wilson(roles['k'],roles['n']),
            'enrolled_or_total':{'precision':wilson(total['both'],total['hint']),'recall':wilson(total['both'],total['gold'])},
            'extraction_errors':errors,
            'limitations':['Rules of v0.3 were developed on this same 327-paper corpus: these are in-sample estimates, not held-out validation.',
                           'Small stratified sample; use the Wilson intervals, and do not extrapolate stratum rates to other corpora.',
                           'Recall uses phase A (blind) marks only; marks added after reveal are reported separately as anchored misses.',
                           'One reviewer is preliminary triage; disagreements need a second blind reviewer and adjudication against the paper.',
                           'Judges faithful reading of abstract text, not clinical validity of the reported results.']}
    return report,joined

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--annotations',type=Path,required=True)
    p.add_argument('--packet',type=Path,default=Path('data/quantitative_gold_review_v01.jsonl'))
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    out=a.output or Path('runs')/('quantitative_gold_review_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
    if out.exists():raise FileExistsError(out)
    report,joined=summarize(a.packet,a.annotations)
    out.mkdir(parents=True)
    (out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    with (out/'blind_marks_joined.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['pmid','stratum','section_index','start','end','quote','kind','anchored','status','matched_mention_ids']);w.writeheader()
        for r in joined:w.writerow({k:("'"+v if isinstance(v,str) and v.startswith(('=','+','-','@')) else v) for k,v in r.items()})
    print(json.dumps({k:report[k] for k in ('papers_completed','precision','blind_recall_correct','count_role_hint_accuracy')},ensure_ascii=False,indent=2));print('Saved:',out)
if __name__=='__main__':main()
