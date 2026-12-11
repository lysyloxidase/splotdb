#!/usr/bin/env python3
"""Recover narrowly formatted estimate/interval/p tuples, without adjudicating measure or outcome."""
from __future__ import annotations
import argparse, hashlib, json, math, re
from collections import Counter
from pathlib import Path
from splotdb_clinical_evidence_v01 import read_papers
from splotdb_clinical_evidence_v02 import sections

START='start_in_normalized_section'; END='end_in_normalized_section'
NUM=r'[+\-−–]?(?:\d+(?:[.·]\d+)?|[.·]\d+)(?:[eE][+\-]?\d+)?'
P=r'(?P<praw>[pP]\s*(?P<op><=|>=|≤|≥|=|<|>)\s*(?P<p>'+NUM+r'))'
CI=r'(?:(?P<level>\d{2}(?:[.·]\d+)?)\s*%\s*(?:CI|confidence interval)\s*[:=]?\s*)?'
BOUNDS=r'(?P<lo>'+NUM+r')\s*(?:to|[–—-])\s*(?P<hi>'+NUM+r')'
# Explicit uppercase abbreviations are allowed without assignment only with a full CI/p tuple.
EXPLICIT=re.compile(r'(?<!\w)(?P<measure>HR|aHR|AHR|OR|RR|MD|SMD)\s*(?:[:=]\s*)?(?P<est>'+NUM+r')\s*[,;]\s*(?P<level>\d{2}(?:[.·]\d+)?)\s*%\s*(?:CI|confidence interval)\s*[:=]?\s*'+BOUNDS+r'\s*[,;]?\s*'+P+r'(?![\w·]|\.\d)')
# Bare estimates must occur inside a single tightly structured parenthesis. Never assume HR or CI level.
BARE=re.compile(r'\(\s*(?P<est>'+NUM+r')\s*\[\s*'+CI+BOUNDS+r'\s*\]\s*[,;]\s*'+P+r'\s*\)')

def sha(b):return hashlib.sha256(b).hexdigest()
def number(s):return float(s.replace('·','.').replace('−','-').replace('–','-'))
def rows(path):return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
def write_rows(path,items):
    with path.open('w',encoding='utf-8') as f:
        for item in items:f.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n')
def section_map(papers):return {(str(p['pmid']),i):(name or 'UNSTRUCTURED',text) for p in papers for i,(name,text) in enumerate(sections(p))}
def verify_span(item,span,text):
    a,b=span[START],span[END]
    if not isinstance(a,int) or not isinstance(b,int) or not 0<=a<b<=len(text) or text[a:b]!=span['raw']:
        raise ValueError('Source span mismatch: '+str(item['pmid']))
def key(item,span):return str(item['pmid']),item['section_index'],span[START],span[END],span['kind']
def check_inputs(candidates,queue,parts):
    used=set(); ids=set(); pending=set()
    for r in candidates:
        if r['candidate_id'] in ids:raise ValueError('Duplicate candidate')
        ids.add(r['candidate_id']); name,text=parts[(str(r['pmid']),r['section_index'])]
        if name!=r['section'] or sha(text.encode())!=r['section_sha256']:raise ValueError('Candidate section mismatch')
        for s in [r['estimate'],*r['linked_statistics']]:
            verify_span(r,s,text);k=key(r,s)
            if k in used:raise ValueError('Duplicate linked span')
            used.add(k)
    for r in queue:
        name,text=parts[(str(r['pmid']),r['section_index'])]
        if name!=r['section'] or sha(text.encode())!=r['section_sha256']:raise ValueError('Queue section mismatch')
        verify_span(r,r,text);k=key(r,r)
        if k in used or k in pending:raise ValueError('Duplicate or linked queue span')
        pending.add(k)
    return used,pending

def recover(papers,candidates,queue):
    parts=section_map(papers);used,pending=check_inputs(candidates,queue,parts)
    result=[]; matched=set(); old_p={(k[0],k[1],k[2],k[3]) for k in used if k[4]=='P_VALUE'}
    for (pid,i),(name,text) in sorted(parts.items()):
        if name not in {'RESULTS','FINDINGS'}:continue
        for pattern,mode in [(EXPLICIT,'EXPLICIT_ABBREVIATION_WITH_INTERVAL_AND_P'),(BARE,'UNLABELED_ESTIMATE_AND_INTERVAL')]:
            for m in pattern.finditer(text):
                g=m.groupdict();est,lo,hi,p=map(number,(g['est'],g['lo'],g['hi'],g['p']))
                level=number(g['level']) if g.get('level') else None
                if not all(map(math.isfinite,(est,lo,hi,p))) or not 0<=p<=1 or (level is not None and not 0<level<100):continue
                pk=(pid,i,*m.span('praw'))
                if pk in old_p or pk in matched:continue
                # Only recover tuples whose p-value was already extracted but left unlinked.
                if (*pk,'P_VALUE') not in pending:continue
                flags=['REQUIRES_SEMANTIC_REVIEW']
                if mode=='UNLABELED_ESTIMATE_AND_INTERVAL':flags.append('MEASURE_UNSPECIFIED')
                if level is None:flags.append('INTERVAL_LEVEL_AND_TYPE_UNSPECIFIED')
                if not lo<=est<=hi:flags.append('ESTIMATE_OUTSIDE_INTERVAL_OR_REVERSED_BOUNDS')
                if g.get('measure') in {'HR','aHR','AHR','OR','RR'} and min(est,lo,hi)<=0:flags.append('NONPOSITIVE_RATIO_REVIEW')
                matched.add(pk)
                result.append({'candidate_id':f'{pid}:{i}:{m.start("est")}:recovery','pmid':pid,'section':name,'section_index':i,'section_sha256':sha(text.encode()),'tuple_start':m.start(),'tuple_end':m.end(),'quote':m.group(),'context':text[max(0,m.start()-220):m.end()+220],'measure_as_written':g.get('measure'),'estimate':est,'interval_first':lo,'interval_second':hi,'interval_level_percent':level,'interval_type':'CONFIDENCE_INTERVAL_AS_WRITTEN' if level is not None else 'UNSPECIFIED','p_value':p,'p_operator':g['op'],'p_span':list(m.span('praw')),'recovery_rule':mode,'flags':flags,'analysis_role':None,'population':None,'outcome':None,'verification_status':'SOURCE_TEXT_MATCHED_SEMANTICS_NOT_VERIFIED','reference_label':'NOT_ANNOTATED'})
    return result

def audit(papers_path,pico_dir,link_summary,output):
    if output.exists():raise FileExistsError(output)
    report=json.loads(link_summary.read_text(encoding='utf-8'))
    corpus_hash=sha(papers_path.read_bytes())
    if corpus_hash!=report['corpus_sha256_reported']:raise ValueError('Original corpus hash mismatch')
    papers=read_papers(papers_path)
    candidates=rows(pico_dir/'pico_candidates.jsonl');queue=rows(pico_dir/'unlinked_review_queue.jsonl')
    if len(candidates)!=report['estimate_candidates'] or Counter(r['kind'] for r in queue)!=Counter(report['unlinked_statistics']):raise ValueError('Link summary count mismatch')
    recovered=recover(papers,candidates,queue)
    pids={str(r['pmid']) for r in queue}|{str(r['pmid']) for r in candidates}
    output.mkdir(parents=True,exist_ok=False)
    write_rows(output/'recovered_candidates.jsonl',recovered)
    write_rows(output/'review_source_abstracts.jsonl',[{k:p.get(k) for k in ('pmid','title','abstract','abstract_sections','publication_types','doi','publication_year')} for p in papers if str(p['pmid']) in pids])
    # Preserve every unlinked row and all prior annotations: no automatic promotion.
    write_rows(output/'original_unlinked_review_queue.jsonl',queue)
    summary={'version':'v0.1','source_sha256':corpus_hash,'papers':len(papers),'prior_candidates':len(candidates),'original_unlinked_preserved':len(queue),'recovered_candidates':len(recovered),'recovered_by_rule':dict(Counter(r['recovery_rule'] for r in recovered)),'review_source_papers':len(pids),'recovered_by_pmid':dict(Counter(r['pmid'] for r in recovered)),'independently_verified':0,'limitations':['Results/FINDINGS only, narrowly formatted numeric tuples with previously unlinked p values.','Unlabeled interval and measure stay unspecified. No automatic outcome, treatment effect, or clinical significance inference.','Source offsets verified against unchanged corpus; recovery is heuristic and not recall or precision validation.','Known MIROCALS/TRICALS cases are development examples, not held-out evaluation.']}
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');return summary

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--papers',type=Path,default=Path('data/pubmed_pilot/papers.jsonl'));p.add_argument('--pico-dir',type=Path,default=Path('runs/pubmed_pico_review_v01'));p.add_argument('--link-summary',type=Path,default=Path('runs/pubmed_outcome_linking_v01/summary.json'));p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(audit(a.papers,a.pico_dir,a.link_summary,a.output),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
