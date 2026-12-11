#!/usr/bin/env python3
"""Conservative candidate linking of explicit estimates and adjacent statistics (v0.2: estimate validity, Quantitative Evidence v0.3 kinds). Not PICO inference."""
import argparse, csv, hashlib, json, re
from collections import Counter, defaultdict
from pathlib import Path

START='start_in_normalized_section'; END='end_in_normalized_section'
NUM=r'[+\-−–]?(?:\d+(?:[.·]\d+)?|[.·]\d+)(?:[eE][+\-]?\d+)?'
GAP=re.compile(r'^[\s,;()\[\]:]*(?:SE\s*[:=]?\s*'+NUM+r'[\s,;()\[\]:]*)?$',re.I)
ANCHORS={'EFFECT_ESTIMATE','ASSOCIATION_ESTIMATE'}; INTERVALS={'CONFIDENCE_INTERVAL','CREDIBLE_INTERVAL'}
LINKABLE={'P_VALUE',*INTERVALS}; STATS={'EFFECT_ESTIMATE',*LINKABLE}
def slot(k):return 'INTERVAL' if k in INTERVALS else k
# Estimate flags are review signals computed against the same adjacent interval, so they do not block linking; they are reported separately.
def bounds(p):
    if p.get('lower') is not None and p.get('upper') is not None:return p['lower'],p['upper']
    if p.get('first_bound') is not None and p.get('second_bound') is not None:return min(p['first_bound'],p['second_bound']),max(p['first_bound'],p['second_bound'])
    return None
def validity(anchor,linked):
    """Checked here against the interval actually linked: extractor flags may refer to another nearby interval."""
    iv=next((r for r in linked if r['kind'] in INTERVALS),None)
    if iv is None:return 'NOT_CHECKED_NO_LINKED_INTERVAL'
    v=anchor['parsed'].get('value');b=bounds(iv['parsed'])
    if v is None or b is None:return 'NOT_CHECKED_NO_VALUE'
    if anchor['parsed'].get('ratio_measure') and b[0]<=0:return 'FLAGGED:RATIO_INTERVAL_INCONSISTENT'
    return 'CONSISTENT_WITH_LINKED_INTERVAL' if b[0]<=v<=b[1] else 'FLAGGED:ESTIMATE_OUTSIDE_INTERVAL'
def digest(b):return hashlib.sha256(b).hexdigest()
def key(r):return (str(r['pmid']),r['section_index'],r[START],r[END],r['kind'])
def span(r):return {k:r[k] for k in ('kind','raw','parsed',START,END,'flags')}
def verify_context(r):
    a,b=r[START],r[END]; c=r['context']; base=max(0,a-220)
    if not (isinstance(a,int) and isinstance(b,int) and 0<=a<b and c[a-base:b-base]==r['raw']):raise ValueError(f'Bad offsets: {key(r)}')
    return base,c

def verify_sections(rows,section_map):
    for r in rows:
        sid=(str(r['pmid']),r['section_index']); label,content=section_map[sid]
        if (label or 'UNSTRUCTURED')!=r['section'] or digest(content.encode())!=r['section_sha256'] or content[r[START]:r[END]]!=r['raw'] or content[max(0,r[START]-220):r[END]+220]!=r['context']:
            raise ValueError(f'Source mismatch: {key(r)}')

def link(rows):
    grouped=defaultdict(list); seen=set()
    for r in rows:
        verify_context(r)
        k=key(r)
        if k in seen:raise ValueError(f'Duplicate mention: {k}')
        seen.add(k); grouped[k[:2]].append(r)
    candidates=[]; used=set()
    for _, group in sorted(grouped.items()):
        group.sort(key=lambda r:(r[START],r[END],r['kind']))
        for i,anchor in enumerate(group):
            if anchor['kind'] not in ANCHORS:continue
            base,ctx=verify_context(anchor); prev=anchor[END]; linked=[]; types=set()
            for nxt in group[i+1:]:
                k=nxt['kind']; a,b=nxt[START],nxt[END]
                # A flagged interval or p value still stops the chain (as in v0.1).
                if k not in LINKABLE or slot(k) in types or nxt['flags'] or a<prev or b>base+len(ctx) or a-prev>60:break
                if nxt['section_sha256']!=anchor['section_sha256'] or ctx[a-base:b-base]!=nxt['raw']:break
                gap=ctx[prev-base:a-base]
                if not GAP.fullmatch(gap):break
                # Do not cross a completed parenthetical into a new one.
                if re.search(r'[)\]]\s*[,;]?\s*[(\[]',gap):break
                if key(nxt) in used:break
                linked.append(nxt);types.add(slot(k));prev=b
            used.add(key(anchor));used.update(key(r) for r in linked)
            status='CANDIDATE_CI_AND_P' if len(types)==2 else 'CANDIDATE_PARTIAL' if types else 'ESTIMATE_ONLY'
            interval=next((r['kind'] for r in linked if r['kind'] in INTERVALS),None)
            candidates.append({'candidate_id':f"{anchor['pmid']}:{anchor['section_index']}:{anchor[START]}",'pmid':str(anchor['pmid']),'section':anchor['section'],'section_index':anchor['section_index'],'section_sha256':anchor['section_sha256'],'scope':anchor['scope'],'link_status':status,'estimate_validity':validity(anchor,linked),'anchor_kind':anchor['kind'],'interval_type':interval,'estimate':span(anchor),'linked_statistics':[span(r) for r in linked],'context':ctx,'population':None,'intervention_or_exposure':None,'comparator':None,'outcome':None,'timepoint':None,'pico_status':'NOT_VERIFIED','review_status':'UNREVIEWED'})
    unlinked=[r for r in rows if r['kind'] in STATS and key(r) not in used]
    return candidates,unlinked

def write_jsonl(path,rows):
    with path.open('w',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
def safe(v):
    if v is None:return ''
    if isinstance(v,(dict,list)):v=json.dumps(v,ensure_ascii=False)
    return "'"+v if isinstance(v,str) and v.startswith(('=','+','-','@','\t','\r')) else v

def audit(mentions,summary_path,output,papers=None):
    if output.exists():raise FileExistsError(output)
    summary=json.loads(summary_path.read_text(encoding='utf-8'))
    raw=mentions.read_bytes();rows=[json.loads(line) for line in raw.splitlines() if line.strip()]
    if dict(Counter(r['kind'] for r in rows))!=summary['mentions_by_kind'] or len({str(r['pmid']) for r in rows})!=summary['papers_with_numeric_mentions']:raise ValueError('Summary and mentions mismatch')
    provenance='MENTION_CONTEXT_ONLY'
    if papers is not None:
        if digest(papers.read_bytes())!=summary['source_sha256']:raise ValueError('Corpus hash differs from quantitative audit')
        from splotdb_clinical_evidence_v01 import read_papers
        from splotdb_clinical_evidence_v02 import sections
        sm={(str(p['pmid']),i):(label,content) for p in read_papers(papers) for i,(label,content) in enumerate(sections(p))}
        verify_sections(rows,sm);provenance='SOURCE_OFFSETS_AND_HASH_VERIFIED'
    candidates,unlinked=link(rows)
    counts=Counter(r['link_status'] for r in candidates); by_validity=defaultdict(Counter)
    for r in candidates:by_validity[r['estimate_validity']][r['link_status']]+=1
    report={'version':'v0.2','source_verification':provenance,'mentions_version':summary.get('version'),'mentions_schema_version':summary.get('schema_version'),'mentions_sha256':digest(raw),'corpus_sha256_reported':summary['source_sha256'],'numeric_mentions':len(rows),'estimate_candidates':len(candidates),'candidate_status':dict(counts),'estimate_validity':dict(sorted(Counter(r['estimate_validity'] for r in candidates).items())),'candidate_status_by_validity':{k:dict(v) for k,v in sorted(by_validity.items())},'anchor_kind':dict(Counter(r['anchor_kind'] for r in candidates)),'linked_interval_type':dict(Counter(r['interval_type'] for r in candidates if r['interval_type'])),'unlinked_statistics':dict(Counter(r['kind'] for r in unlinked)),'pico_verified':0,'limitations':['Adjacent statistic linking is heuristic, not verified association.','estimate_validity compares the estimate with the interval actually linked (extractor flags stay in estimate.flags and may refer to another nearby interval); NOT_CHECKED means no linked interval or no parsed value. Flagged intervals or p values are not linked.','ASSOCIATION_ESTIMATE anchors (r, rs, rho, AUC) are correlations or discrimination, not treatment effects.','No automatic group means, endpoints, PICO, significance, or clinical effect inference.','Unlinked statistics are preserved; sample counts are not linked to outcomes.','No model, database, network or meta-analysis.']}
    output.mkdir(parents=True,exist_ok=False)
    write_jsonl(output/'outcome_candidates.jsonl',candidates);write_jsonl(output/'unlinked_statistics.jsonl',unlinked)
    fields=['candidate_id','pmid','section','scope','link_status','estimate_validity','anchor_kind','interval_type','estimate','linked_statistics','context','population','intervention_or_exposure','comparator','outcome','timepoint','pico_status','review_status']
    with (output/'pico_review.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in candidates:w.writerow({k:safe(r[k]) for k in fields})
    (output/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mentions',type=Path,required=True);p.add_argument('--summary',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--papers',type=Path,default=Path('data/pubmed_pilot/papers.jsonl'));p.add_argument('--mentions-only',action='store_true',help='No full source verification; use only for exploratory audit')
    a=p.parse_args();print(json.dumps(audit(a.mentions,a.summary,a.output,None if a.mentions_only else a.papers),indent=2,ensure_ascii=False))
if __name__=='__main__':main()
