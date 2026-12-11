#!/usr/bin/env python3
"""Source-checked PICO/PECO review seeds; no automated scientific adjudication.
v0.2: a quote must occur exactly once in its scope, or carry a checked seed offset."""
import argparse, csv, hashlib, json, re
from collections import Counter
from pathlib import Path
from splotdb_outcome_linking_v01 import link, verify_sections
from splotdb_clinical_evidence_v01 import read_papers
from splotdb_clinical_evidence_v02 import sections
FIELDS=('population','intervention_or_exposure','comparator','outcome','timepoint','analysis_role')
START='start_in_normalized_section'; END='end_in_normalized_section'

def sha(b): return hashlib.sha256(b).hexdigest()
def read_rows(path): return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
def dump(path,obj): path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def jsonl(path,rows):
    with path.open('w',encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
def safe(s):
    if s is None:return ''
    if isinstance(s,(dict,list)):s=json.dumps(s,ensure_ascii=False)
    return "'"+s if isinstance(s,str) and s.startswith(('=','+','-','@','\t','\r')) else s

def occurrences(q,text): return [m.start() for m in re.finditer('(?='+re.escape(q)+')',text)] # all, incl. overlapping
def offset(entry,name):
    v=entry.get(name)
    if v is not None and (not isinstance(v,int) or isinstance(v,bool) or v<0):raise ValueError('Bad seed '+name+': '+repr(v))
    return v
def unique(cid,key,q,found,entry):
    """found: every (section_index,start) occurrence; optional seed start/section_index select one."""
    start=offset(entry,'start'); idx=offset(entry,'section_index')
    if start is not None or idx is not None:
        found=[(i,p) for i,p in found if (start is None or p==start) and (idx is None or i==idx)]
        if not found:raise ValueError(f'Seed offset does not match quote: {cid} {key} {q!r} start={start} section_index={idx}')
    if len(found)>1:raise ValueError(f'Ambiguous quote in {cid} field {key}: {q!r} occurs {len(found)}x at (section_index,start) {found}; use a longer quote or seed start/section_index')
    return found

def annotate(candidate,seed,parts):
    """Verify source quote occurrence, not the correctness of interpretation."""
    result=dict(candidate); result['field_evidence']={}; result['seed_status']='UNREVIEWED'
    result['analysis_role']=None; result['annotation_origin']=None
    if seed is None:return result
    if seed['candidate_id']!=candidate['candidate_id'] or seed['context_sha256']!=sha(candidate['context'].encode()):
        raise ValueError('Seed context mismatch: '+candidate['candidate_id'])
    if set(seed['fields'])-set(FIELDS):raise ValueError('Unexpected annotation field')
    for key,entry in seed['fields'].items():
        q=entry['quote']; value=entry['value']; mode=entry.get('source','CONTEXT')
        if not isinstance(q,str) or not q or not isinstance(value,str) or not value:raise ValueError('Empty annotation')
        matches=[]
        if mode=='CONTEXT':
            if q not in candidate['context']:raise ValueError('Quote missing from candidate context: '+candidate['candidate_id'])
            i=candidate['section_index']; text=parts[i][1]; base=max(0,candidate['estimate'][START]-220)
            matches=unique(candidate['candidate_id'],key,q,[(i,base+c) for c in occurrences(q,candidate['context'])],entry)
            pos=matches[0][1]
            if text[pos:pos+len(q)]!=q:raise ValueError('Quote missing from verified section')
        elif mode=='FULL_ABSTRACT_OPTIONAL':
            matches=[(i,pos) for i,(_,text) in enumerate(parts) for pos in occurrences(q,text)]
            if not matches and offset(entry,'start') is None and offset(entry,'section_index') is None:continue # no inferred value when absent
            matches=unique(candidate['candidate_id'],key,q,matches,entry)
        else:raise ValueError('Unknown quote mode')
        i,pos=matches[0];result[key]=value
        result['field_evidence'][key]={'quote':q,'section_index':i,'section':parts[i][0] or 'UNSTRUCTURED','start':pos,'end':pos+len(q),'section_sha256':sha(parts[i][1].encode()),'verification':'QUOTE_OCCURRENCE_VERIFIED'}
    result['seed_status']='AI_CONTEXT_ANNOTATION_NOT_INDEPENDENTLY_VALIDATED'
    result['annotation_origin']='AI_REVIEWED_SEED_V01'
    result['pico_status']='NOT_VERIFIED';result['review_status']='REQUIRES_INDEPENDENT_REVIEW'
    return result

def audit(papers,mentions,candidates,summary,seeds,output):
    if output.exists():raise FileExistsError(output)
    report=json.loads(summary.read_text(encoding='utf-8'))
    if sha(papers.read_bytes())!=report['corpus_sha256_reported']:raise ValueError('Corpus hash mismatch')
    if sha(mentions.read_bytes())!=report['mentions_sha256']:raise ValueError('Mentions hash mismatch')
    rows=read_rows(mentions); supplied=read_rows(candidates)
    source=read_papers(papers); by_pmid={str(p['pmid']):p for p in source}
    parts={pid:sections(p) for pid,p in by_pmid.items()}
    sm={(pid,i):(label,text) for pid,pp in parts.items() for i,(label,text) in enumerate(pp)}
    verify_sections(rows,sm)
    reconstructed,unlinked=link(rows)
    if reconstructed!=supplied:raise ValueError('Candidates do not match recomputed linking')
    if report['estimate_candidates']!=len(supplied) or report['numeric_mentions']!=len(rows):raise ValueError('Summary count mismatch')
    seed_rows=read_rows(seeds); seed_map={s['candidate_id']:s for s in seed_rows}
    if len(seed_map)!=len(seed_rows):raise ValueError('Duplicate seed')
    if set(seed_map)-{c['candidate_id'] for c in supplied}:raise ValueError('Seed does not match candidates; use a different seed file for new corpora')
    annotated=[annotate(c,seed_map.get(c['candidate_id']),parts[c['pmid']]) for c in supplied]
    for row in annotated:
        row['source_title']=by_pmid[row['pmid']].get('title');row['source_url']='https://pubmed.ncbi.nlm.nih.gov/'+row['pmid']+'/'
        row['independence_verified']=False;row['clinical_effect_status']='NOT_ADJUDICATED';row['reference_label']='NOT_ANNOTATED'
    output.mkdir(parents=True,exist_ok=False)
    jsonl(output/'pico_candidates.jsonl',annotated)
    jsonl(output/'unlinked_review_queue.jsonl',unlinked)
    # Only requested candidate papers, preserving the original native abstract sections.
    jsonl(output/'candidate_source_abstracts.jsonl',[{k:by_pmid[pid].get(k) for k in ('pmid','title','abstract','abstract_sections','publication_types','doi','publication_year')} for pid in sorted({c['pmid'] for c in supplied})])
    fields=['candidate_id','pmid','source_title','estimate','linked_statistics',*FIELDS,'seed_status','field_evidence','pico_status','review_status','independence_verified']
    with (output/'pico_review.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in annotated:w.writerow({k:safe(row.get(k)) for k in fields})
    result={'version':'v0.2','source_verification':'CORPUS_HASH_MENTIONS_HASH_AND_OFFSETS_VERIFIED','candidates':len(annotated),'source_papers':len({c['pmid'] for c in annotated}),'ai_seeded_candidates':sum(c['annotation_origin'] is not None for c in annotated),'fields_with_source_quotes':{k:sum(c.get(k) is not None for c in annotated) for k in FIELDS},'analysis_roles':dict(Counter(c['analysis_role'] or 'UNREVIEWED' for c in annotated)),'unlinked_statistics_preserved':len(unlinked),'pico_independently_verified':0,'limitations':['Seed interpretations are AI annotations on previously inspected examples; not a trained/generalizable extractor or gold labels.','Quote verification establishes textual provenance only, not semantic or clinical correctness.','Each quote occurs exactly once in its scope (candidate context or whole abstract) or is pinned by a checked seed offset; ambiguous quotes are rejected.','Missing fields stay null. No meta-analysis, clinical truth inference, or model/DB changes.']}
    dump(output/'summary.json',result);return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--papers',type=Path,default=Path('data/pubmed_pilot/papers.jsonl'))
    p.add_argument('--mentions',type=Path,default=Path('runs/pubmed_quantitative_v04/numeric_mentions.jsonl'))
    p.add_argument('--candidates',type=Path,default=Path('runs/pubmed_outcome_linking_v01/outcome_candidates.jsonl'))
    p.add_argument('--summary',type=Path,default=Path('runs/pubmed_outcome_linking_v01/summary.json'))
    p.add_argument('--seeds',type=Path,default=Path('data/pico_ai_seed_v01.jsonl'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(audit(a.papers,a.mentions,a.candidates,a.summary,a.seeds,a.output),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
