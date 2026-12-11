#!/usr/bin/env python3
"""Summarize the v0.2 gold review of Quantitative Evidence v0.3.

Recall: blind (phase A) marks on a stratified paper sample, Horvitz-Thompson ratio estimator over the
completed/skipped prefix of the fixed order, Taylor-linearised variance with finite-population correction,
logit-scale t interval. Precision: census of rare kinds and simple random samples of p-values and counts,
Wilson intervals on the cluster (paper) effective sample size. Several reviewers: agreement and adjudication list.
"""
from __future__ import annotations
import argparse, codecs, csv, hashlib, io, json, math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

VERSION='v0.2'
GROUP={'P_VALUE':'P_VALUE','CONFIDENCE_INTERVAL':'INTERVAL','CREDIBLE_INTERVAL':'INTERVAL','EFFECT_ESTIMATE':'EFFECT',
       'ASSOCIATION_ESTIMATE':'ASSOCIATION','SAMPLE_SIZE_MENTION':'COUNT','ANIMAL_COUNT':'COUNT','NON_PARTICIPANT_COUNT':'COUNT'}
GROUPS=['P_VALUE','INTERVAL','EFFECT','ASSOCIATION','COUNT']
VERDICTS={'CORRECT','WRONG_VALUE_OR_SPAN','WRONG_KIND','NOT_A_STATISTIC','UNSURE'}
ROLES={'ENROLLED_OR_TOTAL','ARM_OR_CONTROL_GROUP','SCREENED','EXCLUDED_OR_WITHDRAWN','COMPLETED_OR_ANALYZED','EVENT_OR_OUTCOME','SUBGROUP',
       'DEMOGRAPHIC_SUBSET','PLANNED','OTHER_STUDY_OR_BACKGROUND','PROPORTION_DENOMINATOR','ANIMAL','NOT_A_COUNT','UNCLEAR'}
REQUIRED=['record_type','task','order','pmid','status','section_index','start','end','quote','kind','role','mention_id','verdict','anchored','retracted','reviewer','packet_sha256']
WIDE_MARK=80
# Two-sided 97.5% t quantiles; larger df use the normal value.
T975={1:12.706,2:4.303,3:3.182,4:2.776,5:2.571,6:2.447,7:2.365,8:2.306,9:2.262,10:2.228,11:2.201,12:2.179,13:2.160,14:2.145,15:2.131,
      16:2.120,17:2.110,18:2.101,19:2.093,20:2.086,21:2.080,22:2.074,23:2.069,24:2.064,25:2.060,26:2.056,27:2.052,28:2.048,29:2.045,30:2.042,40:2.021,60:2.000,120:1.980}

def sha(b):return hashlib.sha256(b).hexdigest()
def canonical(obj):return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def t975(df):return T975.get(df) or next((v for k,v in sorted(T975.items()) if k>=df),1.96)

def wilson(k,n,z=1.96):
    if not n:return None
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*math.sqrt(max(0.0,p*(1-p)/n+z*z/(4*n*n)))
    return [round(max(0.0,(c-h)/d),4),round(min(1.0,(c+h)/d),4)]

def unneutralize(v):
    # The page prefixes "'" to formula-like cells and to cells already starting with "'"; strip exactly one.
    return v[1:] if v.startswith("'") and v[1:2] in ('=','+','-','@','\t','\r',"'") else v

def load_packet(path):
    lines=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
    header=lines[0]
    if header.get('record')!='PACKET':raise ValueError('Packet must start with a PACKET header record')
    items_raw=[{k:v for k,v in r.items() if k not in ('record','packet_sha256')} for r in lines[1:]]
    head={k:v for k,v in header.items() if k!='packet_sha256'}
    if sha(canonical({'header':head,'items':items_raw}).encode())!=header['packet_sha256'] or any(r.get('packet_sha256')!=header['packet_sha256'] for r in lines[1:]):
        raise ValueError('Packet content does not match its packet_sha256 (edited or truncated packet)')
    items={r['order']:r for r in items_raw}
    if sorted(items)!=list(range(len(items))):raise ValueError('Packet orders must be unique and contiguous')
    recall=Counter(r['stratum'] for r in items_raw if r['task']=='RECALL')
    for name,v in header['recall_strata'].items():
        if recall.get(name,0)!=v['n'] or v['N']<v['n']:raise ValueError(f'Recall stratum {name} does not match packet items')
    if set(recall)-set(header['recall_strata']):raise ValueError('Recall item in an undeclared stratum')
    return header,items

def decode(path,raw):
    if raw.startswith((codecs.BOM_UTF16_LE,codecs.BOM_UTF16_BE)):return raw.decode('utf-16'),None
    try:return raw.decode('utf-8-sig'),None
    except UnicodeDecodeError:
        try:return raw.decode('cp1250'),f'{path.name}: not UTF-8, decoded as cp1250 (re-saved in a spreadsheet?)'
        except UnicodeDecodeError as e:raise ValueError(f'{path}: cannot decode ({e}); export again from the page') from None

def read_annotations(path,header,items):
    raw=path.read_bytes();text,warning=decode(path,raw)
    first=text.split('\n',1)[0];delim=max((',',';','\t'),key=first.count)
    reader=csv.DictReader(io.StringIO(text,newline=''),delimiter=delim)
    if not reader.fieldnames or [c for c in REQUIRED if c not in reader.fieldnames]:
        raise ValueError(f'{path}: missing columns {[c for c in REQUIRED if c not in (reader.fieldnames or [])]} (export again from the page; do not re-save in a spreadsheet)')
    mention_owner={e['mention_id']:o for o,it in items.items() for e in it['extractions']}
    marks=defaultdict(dict); verdicts={}; papers={}; reviewers=set()
    for r in reader:
        where=f'{path.name}:line {reader.line_num}'
        try:
            if None in r or any(v is None for v in r.values()):raise ValueError('wrong number of fields')
            r={k:unneutralize(v) for k,v in r.items()}
            if r['packet_sha256']!=header['packet_sha256']:raise ValueError('annotations belong to a different packet')
            reviewers.add(r['reviewer'].strip())
            order=int(r['order']);it=items.get(order)
            if it is None or it['pmid']!=r['pmid'] or it['task']!=r['task']:raise ValueError('paper not in packet')
            if r['record_type']=='PAPER':
                if r['status'] not in ('NOT_STARTED','IN_PROGRESS','COMPLETED','SKIPPED'):raise ValueError('bad status')
                papers[order]={'status':r['status'],'skip_reason':r.get('skip_reason',''),'notes':r.get('notes',''),'no_stats_confirmed':r.get('no_stats_confirmed','')=='1'}
            elif r['record_type']=='MARK':
                if r['kind'] not in GROUPS:raise ValueError(f'unknown mark kind {r["kind"]}')
                i,a,b=int(r['section_index']),int(r['start']),int(r['end'])
                if not (0<=i<len(it['sections']) and 0<=a<b<=len(it['sections'][i]['text'])) or it['sections'][i]['text'][a:b]!=r['quote']:raise ValueError('mark offsets do not match source')
                if r['role'] and r['role'] not in ROLES:raise ValueError('unknown role')
                marks[order][(i,a,b,r['kind'],r['anchored'])]={'section_index':i,'start':a,'end':b,'quote':r['quote'],'kind':r['kind'],'role':r['role'],
                                                                 'anchored':r['anchored']=='1','retracted':r['retracted']=='1'}
            elif r['record_type']=='VERDICT':
                if mention_owner.get(r['mention_id'])!=order:raise ValueError(f'mention {r["mention_id"]} is not shown in this paper')
                if r['verdict'] and r['verdict'] not in VERDICTS:raise ValueError('unknown verdict')
                if r['role'] and r['role'] not in ROLES:raise ValueError('unknown role')
                old=verdicts.get(r['mention_id'])
                if old and (old['verdict'],old['role'])!=(r['verdict'],r['role']):raise ValueError('conflicting duplicate verdict')
                verdicts[r['mention_id']]={'verdict':r['verdict'],'role':r['role']}
            else:raise ValueError('unknown record_type')
        except (ValueError,KeyError,TypeError,AttributeError) as e:raise ValueError(f'{where}: {e}') from None
    if len(reviewers)!=1 or '' in reviewers:raise ValueError(f'{path}: expected exactly one non-empty reviewer per file, got {sorted(reviewers)}')
    return {'reviewer':reviewers.pop(),'file':str(path),'sha256':sha(raw),'warning':warning,'papers':papers,
            'marks':{o:list(m.values()) for o,m in marks.items()},'verdicts':verdicts}

def _matching(left,right,edges):
    """Maximum-cardinality bipartite matching (augmenting paths); neighbours are tried in the given preference order."""
    owner={}
    def augment(u,seen):
        for v in edges.get(u,[]):
            if v in seen:continue
            seen.add(v)
            if v not in owner or augment(owner[v],seen):owner[v]=u;return True
        return False
    for u in left:augment(u,set())
    return {u:v for v,u in owner.items()}

def match(marks,extractions):
    """Blind mark <-> extraction, one-to-one, maximum cardinality: same kind group first, then any kind."""
    def edges(same):
        out={}
        for m_i,m in enumerate(marks):
            cand=[]
            for e in extractions:
                if e['section_index']!=m['section_index'] or (GROUP[e['kind']]==m['kind'])!=same:continue
                ov=min(m['end'],e['end_in_normalized_section'])-max(m['start'],e['start_in_normalized_section'])
                if ov>0:cand.append((-ov,e['start_in_normalized_section'],e['end_in_normalized_section'],e['mention_id']))
            out[m_i]=[c[3] for c in sorted(cand)]
        return out
    first=_matching(range(len(marks)),None,edges(True))
    used=set(first.values());rest=[m for m in range(len(marks)) if m not in first]
    other={m:[e for e in v if e not in used] for m,v in edges(False).items() if m in rest}
    second=_matching(rest,None,other)
    return {**{m:(e,True) for m,e in first.items()},**{m:(e,False) for m,e in second.items()}}

def mark_status(m,hit,verdicts):
    if hit is None:return 'MISSED'
    mid,same=hit
    if not same:return 'FOUND_OTHER_KIND'
    v=verdicts.get(mid,{}).get('verdict','')
    return 'FOUND_CORRECT' if v=='CORRECT' else 'FOUND_UNSURE' if v in ('UNSURE','') else 'FOUND_NOT_CORRECT'

def analysed_recall(ann,items):
    """Longest prefix of the fixed recall order whose papers are COMPLETED or SKIPPED; later completions are excluded."""
    order=sorted(o for o,it in items.items() if it['task']=='RECALL'); prefix=[]; after=[]
    for o in order:
        status=ann['papers'].get(o,{}).get('status')
        if after or status not in ('COMPLETED','SKIPPED'):after.append(o)
        else:prefix.append(o)
    return [o for o in prefix if ann['papers'][o]['status']=='COMPLETED'],[o for o in prefix if ann['papers'][o]['status']=='SKIPPED'],[o for o in after if ann['papers'].get(o,{}).get('status')=='COMPLETED']

def paper_recall_counts(ann,items,o,include_retracted=True):
    it=items[o]; marks=[m for m in ann['marks'].get(o,[]) if not m['anchored'] and (include_retracted or not m['retracted'])]
    hits=match(marks,it['extractions']); out=defaultdict(Counter); rows=[]
    for m_i,m in enumerate(marks):
        status=mark_status(m,hits.get(m_i),ann['verdicts']); g=m['kind']
        out[g]['n']+=1;out[g]['detected_any']+=status!='MISSED';out[g]['detected']+=status not in ('MISSED','FOUND_OTHER_KIND')
        out[g]['correct']+=status=='FOUND_CORRECT';out[g]['unsure']+=status=='FOUND_UNSURE';out[g]['wide']+=m['end']-m['start']>WIDE_MARK
        if m['role']=='ENROLLED_OR_TOTAL':
            out['ROLE']['n']+=1
            if status=='FOUND_CORRECT':
                e=next(x for x in it['extractions'] if x['mention_id']==hits[m_i][0])
                out['ROLE']['correct']+=e['count_role_hint']=='ENROLLED_OR_TOTAL'
        rows.append({**m,'status':status,'matched_mention_id':hits.get(m_i,(None,))[0] or ''})
    return out,rows

def ht_ratio(per_paper,strata,num,den,group):
    """Horvitz-Thompson ratio estimator: sum_h (N_h/n_h) sum_i num / sum_h (N_h/n_h) sum_i den."""
    n_h=Counter(s for s,_ in per_paper); a=b=0.0
    for s,c in per_paper:
        w=strata[s]['N']/n_h[s]; a+=w*c[group][num]; b+=w*c[group][den]
    return a/b if b else None

def ht_interval(per_paper,strata,num,den,group):
    """Estimate plus logit-scale t interval from the Taylor-linearised ratio variance with FPC.

    Returns (estimate, interval, reason): the estimate is None when a recall stratum has no analysed paper
    (it would describe another population); the interval is None when it cannot be estimated honestly."""
    present=Counter(s for s,_ in per_paper);missing=[s for s in strata if s not in present]
    r=ht_ratio(per_paper,strata,num,den,group)
    if missing:return None,None,'strata without analysed papers: '+', '.join(missing)
    if r is None:return None,None,'no blind marks of this kind'
    single=[s for s,n in present.items() if n<2]
    if single:return r,None,'variance not estimable: fewer than 2 analysed papers in '+', '.join(single)
    X=sum(strata[s]['N']/present[s]*c[group][den] for s,c in per_paper);V=0.0
    for s in present:
        e=[c[group][num]-r*c[group][den] for t,c in per_paper if t==s];n=len(e);N=strata[s]['N'];mean=sum(e)/n
        V+=N*N*(1-n/N)*(sum((x-mean)**2 for x in e)/(n-1))/n
    se=math.sqrt(V)/X;df=sum(n-1 for n in present.values())
    if r<=0 or r>=1:return r,None,'boundary estimate (0 or 1): logit interval undefined; see sample counts'
    lo=math.log(r/(1-r));h=t975(df)*se/(r*(1-r));expit=lambda x:1/(1+math.exp(-x))
    return r,[round(expit(lo-h),4),round(expit(lo+h),4)],None

def recall_report(ann,items,header):
    done,skipped,out_of_order=analysed_recall(ann,items); strata=header['recall_strata']
    per=[(items[o]['stratum'],paper_recall_counts(ann,items,o)[0]) for o in done]
    per_sens=[(items[o]['stratum'],paper_recall_counts(ann,items,o,False)[0]) for o in done]
    no_marks=[o for o in done if not any(not m['anchored'] for m in ann['marks'].get(o,[]))]
    rep={'papers_analysed':len(done),'papers_skipped':[{'pmid':items[o]['pmid'],'reason':ann['papers'][o]['skip_reason']} for o in skipped],
         'completed_out_of_order_excluded':[items[o]['pmid'] for o in out_of_order],
         'analysed_by_stratum':{s:sum(1 for t,_ in per if t==s) for s in strata},
         'papers_without_blind_marks':{'n':len(no_marks),'confirmed_no_statistics':sum(ann['papers'][o]['no_stats_confirmed'] for o in no_marks)},
         'interval_method':'Taylor-linearised HT ratio variance with FPC, logit scale, t(df=sum(n_h-1)); approximate (simulated coverage ~91-93% at 22 papers)',
         'by_group':{}}
    for g in GROUPS:
        tot=Counter()
        for _,c in per:tot.update(c[g])
        r={'blind_marks':tot['n'],'papers_with_marks':sum(1 for _,c in per if c[g]['n']),'wide_marks':tot['wide'],'unsure_matches':tot['unsure'],
           'weighted_marks_by_stratum':{s:round(strata[s]['N']/max(1,rep['analysed_by_stratum'][s])*sum(c[g]['n'] for t,c in per if t==s),2) for s in strata}}
        for name in ('correct','detected','detected_any'):
            est,ci,why=ht_interval(per,strata,name,'n',g)
            r[name]={'ht_estimate':None if est is None else round(est,4),'ci95':ci,'not_estimable':why,'sample_k':tot[name]}
        est,_,_=ht_interval(per_sens,strata,'correct','n',g)
        r['correct_excluding_retracted_marks']=None if est is None else round(est,4)
        rep['by_group'][g]=r
    role=Counter()
    for _,c in per:role.update(c['ROLE'])
    rep['enrolled_total_recall_from_blind_roles']={'blind_marks_with_total_role':role['n'],'found_correct_and_hinted_total':role['correct'],
        'note':'unweighted sample counts; roles on blind marks are optional'}
    return rep

def cluster_wilson(by_paper,N=None):
    """Wilson interval on the effective sample size n/deff (paper clustering), with FPC (1-n/N) when N is given."""
    n=sum(t for _,t in by_paper.values());k=sum(c for c,_ in by_paper.values());m=len(by_paper)
    if not n:return None,None
    p=k/n;deff=1.0
    if m>1 and 0<p<1:
        v_cl=m/(m-1)*sum((c-p*t)**2 for c,t in by_paper.values())/n/n
        deff=max(1.0,v_cl/(p*(1-p)/n))
    n_eff=n/deff
    if N:n_eff=n_eff/max(1e-9,1-n/N) if n<N else float('inf')
    if math.isinf(n_eff):return [round(p,4),round(p,4)],round(deff,3)
    return wilson(p*n_eff,n_eff),round(deff,3)

def precision_report(ann,items,header):
    """Census groups use every judged rare-kind extraction (recall prefix + precision task); SRS groups the precision task only."""
    design=header['precision_design']; done,_,_=analysed_recall(ann,items)
    pool=defaultdict(list); unjudged=Counter(); confusion=Counter()
    for o,it in items.items():
        status=ann['papers'].get(o,{}).get('status')
        if not (it['task']=='PRECISION' or (it['task']=='RECALL' and o in done)) or status!='COMPLETED':continue
        for e in it['extractions']:
            g=GROUP[e['kind']]
            if it['task']=='RECALL' and design[g]['mode']=='SRS':continue
            v=ann['verdicts'].get(e['mention_id'],{}).get('verdict','')
            if not v:unjudged[g]+=1;continue
            pool[g].append((it['pmid'],v)); confusion[(g,v)]+=1
    rep={}
    for g in GROUPS:
        vs=pool[g]; n=sum(v!='UNSURE' for _,v in vs); k=sum(v=='CORRECT' for _,v in vs); u=sum(v=='UNSURE' for _,v in vs)
        by_paper=defaultdict(lambda:[0,0])
        for p,v in vs:
            if v!='UNSURE':by_paper[p][0]+=v=='CORRECT';by_paper[p][1]+=1
        census_total=design[g]['N_outside_recall']+sum(GROUP[e['kind']]==g for it in items.values() if it['task']=='RECALL' for e in it['extractions'])
        srs=design[g]['mode']=='SRS'
        ci,deff=cluster_wilson({p:tuple(x) for p,x in by_paper.items()},design[g]['N_outside_recall'] if srs else None)
        rep[g]={'mode':design[g]['mode'],'population_outside_recall':design[g]['N_outside_recall'],'judged':len(vs),'unjudged_in_completed':unjudged[g],
                'census_coverage':f"{len(vs)}/{census_total}" if not srs else None,'sampling_fraction':round(len(vs)/design[g]['N_outside_recall'],3) if srs and design[g]['N_outside_recall'] else None,
                'papers':len(by_paper),'correct':k,'unsure':u,'precision_excluding_unsure':round(k/n,4) if n else None,
                'precision_unsure_as_wrong':round(k/len(vs),4) if vs else None,'precision_unsure_as_correct':round((k+u)/len(vs),4) if vs else None,
                'ci95':ci,'design_effect':deff,
                'ci_scope':'sampled population (FPC applied)' if srs else 'papers like these (census of this corpus is exact)',
                'wilson95_naive':wilson(k,n),'verdicts':{v:confusion[(g,v)] for v in sorted(VERDICTS) if confusion[(g,v)]}}
    return rep

def role_report(ann,items):
    """Role-hint accuracy on the simple random sample of count mentions (precision task), correct extractions only."""
    c=Counter()
    for o,it in items.items():
        if it['task']!='PRECISION' or ann['papers'].get(o,{}).get('status')!='COMPLETED':continue
        for e in it['extractions']:
            v=ann['verdicts'].get(e['mention_id'],{})
            if GROUP[e['kind']]!='COUNT' or v.get('verdict')!='CORRECT' or not v.get('role'):continue
            hint='ANIMAL' if e['count_role_hint']=='POSSIBLE_ANIMAL' else e['count_role_hint']
            c['n']+=1;c['resolved']+=hint!='UNRESOLVED';c['agree']+=hint==v['role'];c['agree_resolved']+=hint!='UNRESOLVED' and hint==v['role']
            c['hint_total']+=hint=='ENROLLED_OR_TOTAL';c['gold_total']+=v['role']=='ENROLLED_OR_TOTAL';c['both_total']+=hint==v['role']=='ENROLLED_OR_TOTAL'
    rate=lambda k,n:{'k':k,'n':n,'rate':round(k/n,4) if n else None,'wilson95':wilson(k,n)}
    return {'scope':'count SRS of the precision task, extractions judged CORRECT; UNRESOLVED hints are abstentions',
            'hint_coverage':rate(c['resolved'],c['n']),'accuracy_all':rate(c['agree'],c['n']),'accuracy_resolved_hints':rate(c['agree_resolved'],c['resolved']),
            'enrolled_or_total_precision_among_extracted':rate(c['both_total'],c['hint_total']),'enrolled_or_total_recall_among_extracted':rate(c['both_total'],c['gold_total'])}

def kappa(pairs):
    if not pairs:return None
    n=len(pairs);po=sum(a==b for a,b in pairs)/n;ca=Counter(a for a,_ in pairs);cb=Counter(b for _,b in pairs)
    pe=sum(ca[x]*cb[x] for x in set(ca)|set(cb))/n/n
    if pe>=1:return {'n':n,'observed':round(po,4),'kappa':None,'note':'kappa undefined: both reviewers used a single category'}
    return {'n':n,'observed':round(po,4),'kappa':round((po-pe)/(1-pe),4)}

PSEUDO_KIND={'INTERVAL':'CONFIDENCE_INTERVAL','EFFECT':'EFFECT_ESTIMATE','ASSOCIATION':'ASSOCIATION_ESTIMATE','COUNT':'SAMPLE_SIZE_MENTION','P_VALUE':'P_VALUE'}

def agreement_block(a,b,items,task_filter):
    name=f"{a['reviewer']}|{b['reviewer']}";dis=[]
    shared=[o for o,it in items.items() if task_filter(it['task']) and a['papers'].get(o,{}).get('status')==b['papers'].get(o,{}).get('status')=='COMPLETED']
    v2=[];v5=[];rp=[];mrp=[];tp=fa=fb=exact=0;jac=[]
    def add(o,item,field,raw,va,vb):dis.append({'pair':name,'task':items[o]['task'],'pmid':items[o]['pmid'],'field':field,'item':item,'raw':raw,'a':va,'b':vb})
    for o in shared:
        for e in items[o]['extractions']:
            va,vb=a['verdicts'].get(e['mention_id'],{}),b['verdicts'].get(e['mention_id'],{})
            if va.get('verdict') and vb.get('verdict'):
                v2.append((va['verdict']=='CORRECT',vb['verdict']=='CORRECT'));v5.append((va['verdict'],vb['verdict']))
                if va['verdict']!=vb['verdict']:add(o,e['mention_id'],'verdict',e['raw'],va['verdict'],vb['verdict'])
            if va.get('role') and vb.get('role'):
                rp.append((va['role'],vb['role']))
                if va['role']!=vb['role']:add(o,e['mention_id'],'role',e['raw'],va['role'],vb['role'])
        if items[o]['task']=='PRECISION':continue
        ma=[m for m in a['marks'].get(o,[]) if not m['anchored']];mb=[m for m in b['marks'].get(o,[]) if not m['anchored']]
        pseudo=[{'mention_id':f'b{k}','kind':PSEUDO_KIND[m['kind']],'section_index':m['section_index'],'start_in_normalized_section':m['start'],'end_in_normalized_section':m['end']} for k,m in enumerate(mb)]
        hits={k:int(v[0][1:]) for k,v in match(ma,pseudo).items() if v[1]}
        tp+=len(hits);fa+=len(ma)-len(hits);fb+=len(mb)-len(hits)
        for ka,kb in hits.items():
            x,y=ma[ka],mb[kb];inter=min(x['end'],y['end'])-max(x['start'],y['start']);union=max(x['end'],y['end'])-min(x['start'],y['start'])
            jac.append(inter/union);exact+=(x['start'],x['end'])==(y['start'],y['end'])
            if (x['start'],x['end'])!=(y['start'],y['end']):add(o,'blind mark span','span',x['quote']+' | '+y['quote'],f"{x['start']}-{x['end']}",f"{y['start']}-{y['end']}")
            if x['kind']=='COUNT' and x['role'] and y['role']:
                mrp.append((x['role'],y['role']))
                if x['role']!=y['role']:add(o,'blind mark role','mark_role',x['quote'],x['role'],y['role'])
        for k,m in enumerate(ma):
            if k not in hits:add(o,'blind mark only in '+a['reviewer'],'mark',m['quote'],m['kind'],'')
        for k,m in enumerate(mb):
            if k not in set(hits.values()):add(o,'blind mark only in '+b['reviewer'],'mark',m['quote'],'',m['kind'])
    block={'shared_completed_papers':len(shared),'verdict_correct_vs_not':kappa(v2),'verdict_5_categories':kappa(v5),'role_on_extractions':kappa(rp),
           'role_on_blind_count_marks':kappa(mrp),'blind_mark_f1':round(2*tp/(2*tp+fa+fb),4) if tp+fa+fb else None,'blind_marks_matched':tp,
           'only_first':fa,'only_second':fb,'exact_span_agreement':round(exact/tp,4) if tp else None,'mean_span_jaccard':round(sum(jac)/len(jac),4) if jac else None}
    return block,dis

def agreement(anns,items):
    out={};dis=[]
    for i in range(len(anns)):
        for j in range(i+1,len(anns)):
            a,b=anns[i],anns[j];name=f"{a['reviewer']}|{b['reviewer']}"
            main,d1=agreement_block(a,b,items,lambda t:t!='CALIBRATION');calib,d2=agreement_block(a,b,items,lambda t:t=='CALIBRATION')
            out[name]={**main,'calibration':calib};dis+=d1+d2
    return out,dis

def summarize(packet_path,annotation_paths):
    header,items=load_packet(packet_path)
    anns=[read_annotations(p,header,items) for p in annotation_paths]
    if len({a['reviewer'] for a in anns})!=len(anns):raise ValueError('Each annotation file must come from a different reviewer')
    per_reviewer={};joined=[]
    for ann in anns:
        done,_,_=analysed_recall(ann,items)
        for o in done:
            for r in paper_recall_counts(ann,items,o)[1]:joined.append({'reviewer':ann['reviewer'],'pmid':items[o]['pmid'],'stratum':items[o]['stratum'],**r})
        per_reviewer[ann['reviewer']]={'annotations':ann['file'],'annotations_sha256':ann['sha256'],'input_warning':ann['warning'],
            'calibration_completed':sum(1 for o,it in items.items() if it['task']=='CALIBRATION' and ann['papers'].get(o,{}).get('status')=='COMPLETED'),
            'recall':recall_report(ann,items,header),'precision':precision_report(ann,items,header),'count_roles':role_report(ann,items)}
    agree,disagreements=agreement(anns,items)
    report={'version':VERSION,'summarizer_sha256':sha(Path(__file__).read_bytes()),'created_utc':datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
            'packet':str(packet_path),'packet_sha256':header['packet_sha256'],'extractor':header['extractor'],'codebook_sha256':header.get('codebook_sha256'),
            'source_sha256':header['source_sha256'],'in_sample':header['in_sample'],'recall_strata':header['recall_strata'],'precision_design':header['precision_design'],
            'reviewers':per_reviewer,'agreement':agree,
            'limitations':[('Held-out packet: no paper overlaps the development corpus (near-duplicates and shared trials are flagged by the held-out sampler, not excluded).' if header['in_sample']=='NONE'
                            else 'In-sample evaluation: the v0.3 rules were developed on this corpus, so rates are optimistic.'),
                           'Recall uses blind phase A marks of the analysed prefix only; anchored marks are excluded, retracted marks are included (sensitivity value excludes them).',
                           'Recall estimate is withheld until every stratum has an analysed paper; its interval until every stratum has two. Intervals are approximate (~91-93% simulated coverage).',
                           'Precision for EFFECT/ASSOCIATION/INTERVAL is a census of this corpus; its interval describes papers like these, not sampling error.',
                           'A single reviewer is preliminary triage; publishable numbers need a second blind reviewer, the agreement section and adjudication.',
                           'Judges faithful reading of abstract text, not clinical validity of results.']}
    return report,joined,disagreements

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--annotations',type=Path,action='append',required=True,help='exported CSV; repeat once per reviewer')
    p.add_argument('--packet',type=Path,default=Path('data/quantitative_gold_review_v02.jsonl'))
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    out=a.output or Path('runs')/('quantitative_gold_review_v02_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
    if out.exists():raise FileExistsError(out)
    report,joined,disagreements=summarize(a.packet,a.annotations)
    out.mkdir(parents=True)
    (out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    def write(name,rows,fields):
        with (out/name).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader()
            for r in rows:w.writerow({k:("'"+v if isinstance(v,str) and v.startswith(('=','+','-','@',"'")) else v) for k,v in r.items()})
    write('blind_marks_joined.csv',joined,['reviewer','pmid','stratum','section_index','start','end','quote','kind','role','anchored','retracted','status','matched_mention_id'])
    write('adjudication.csv',disagreements,['pair','task','pmid','field','item','raw','a','b'])
    brief={}
    for r,v in report['reviewers'].items():
        rec=v['recall']['by_group'];brief[r]={'recall_correct':{g:rec[g]['correct']['ht_estimate'] if rec[g]['correct']['ht_estimate'] is not None else 'n/a: '+str(rec[g]['correct']['not_estimable']) for g in GROUPS},
            'precision':{g:v['precision'][g]['precision_excluding_unsure'] for g in GROUPS},'warning':v['input_warning']}
    print(json.dumps(brief,ensure_ascii=False,indent=2));print('Saved:',out)
if __name__=='__main__':main()
