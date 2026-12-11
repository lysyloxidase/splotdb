#!/usr/bin/env python3
"""Build a stratified, extraction-independent gold-review packet for Quantitative Evidence v0.3 (offline HTML + JSONL)."""
from __future__ import annotations
import argparse, hashlib, json
from collections import defaultdict
from pathlib import Path
from splotdb_clinical_evidence_v01 import read_papers
from splotdb_clinical_evidence_v02 import sections, infer_design

VERSION='v0.1'
TOOLS=Path(__file__).resolve().parent
TEMPLATE=TOOLS/'quantitative_gold_review_v01.template.html'
CLINICAL={'RANDOMIZED_CONTROLLED_TRIAL','CLINICAL_TRIAL','OBSERVATIONAL_STUDY','POST_HOC_OR_SECONDARY_ANALYSIS'}
# Sample sizes per stratum; papers are drawn by hash order, never by what the extractor found (keeps recall unbiased).
STRATA={'CLINICAL':20,'UNKNOWN_DESIGN':6,'OTHER':4}
SEED='splotdb-quant-gold-v01'

def sha(b):return hashlib.sha256(b).hexdigest()

def stratum(design):
    return 'CLINICAL' if design in CLINICAL else 'UNKNOWN_DESIGN' if design=='UNKNOWN' else 'OTHER'

def sample(papers,strata=STRATA,seed=SEED):
    by=defaultdict(list)
    for p in papers:by[stratum(infer_design(p)['design'])].append(p)
    chosen=[]
    for name,n in strata.items():
        pool=sorted(by[name],key=lambda p:sha(f'{seed}:{p["pmid"]}'.encode()))
        chosen+=[(name,len(by[name]),p) for p in pool[:n]]
    return chosen

def build(papers_path,mentions_path,summary_path,output,html_output):
    if output.exists() or html_output.exists():raise FileExistsError(output if output.exists() else html_output)
    summary=json.loads(summary_path.read_text(encoding='utf-8'))
    if summary.get('version')!='v0.3':raise ValueError('Expected Quantitative Evidence v0.3 summary')
    if sha(papers_path.read_bytes())!=summary['source_sha256']:raise ValueError('Corpus hash differs from extraction run')
    if sha(mentions_path.read_bytes())!=summary['outputs']['numeric_mentions.jsonl']['sha256']:raise ValueError('Mentions hash differs from summary')
    mentions=defaultdict(list)
    for line in mentions_path.read_text(encoding='utf-8').splitlines():
        r=json.loads(line);mentions[r['pmid']].append(r)
    items=[]
    for order,(name,size,p) in enumerate(sample(read_papers(papers_path))):
        parts=[(label or 'UNSTRUCTURED',text) for label,text in sections(p)]
        rows=mentions[str(p['pmid'])]
        for r in rows:
            label,text=parts[r['section_index']]
            if text[r['start_in_normalized_section']:r['end_in_normalized_section']]!=r['raw'] or sha(text.encode())!=r['section_sha256']:
                raise ValueError('Mention does not match source: '+r['mention_id'])
        items.append({'order':order,'pmid':str(p['pmid']),'title':p.get('title') or '','stratum':name,'stratum_size':size,
                      'design_v02':infer_design(p)['design'],
                      'sections':[{'index':i,'label':label,'text':text,'sha256':sha(text.encode())} for i,(label,text) in enumerate(parts)],
                      'extractions':[{k:r[k] for k in ('mention_id','kind','section_index','start_in_normalized_section','end_in_normalized_section','raw','parsed','count_role_hint','flags','notes')} for r in rows]})
    packet={'version':VERSION,'seed':SEED,'strata':STRATA,'source_sha256':summary['source_sha256'],
            'mentions_sha256':summary['outputs']['numeric_mentions.jsonl']['sha256'],'extractor':{'version':summary['version'],'sha256':summary['tool']['sha256']},
            'items':items}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',encoding='utf-8') as f:
        for item in items:f.write(json.dumps({**{k:packet[k] for k in ('version','seed','source_sha256','mentions_sha256')},**item},ensure_ascii=False)+'\n')
    data=json.dumps(packet,ensure_ascii=False).replace('</','<\\/')
    html_output.write_text(TEMPLATE.read_text(encoding='utf-8').replace('__PACKET_JSON__',data),encoding='utf-8')
    return {'items':len(items),'by_stratum':{s:sum(i['stratum']==s for i in items) for s in STRATA},
            'extractions':sum(len(i['extractions']) for i in items),'packet':str(output),'html':str(html_output),'packet_sha256':sha(output.read_bytes())}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--papers',type=Path,default=Path('data/pubmed_pilot/papers.jsonl'))
    p.add_argument('--mentions',type=Path,default=Path('runs/pubmed_quantitative_tool_v03/numeric_mentions.jsonl'))
    p.add_argument('--summary',type=Path,default=Path('runs/pubmed_quantitative_tool_v03/summary.json'))
    p.add_argument('--output',type=Path,default=Path('data/quantitative_gold_review_v01.jsonl'))
    p.add_argument('--html',type=Path,default=Path('tools/quantitative_gold_review_v01.html'))
    a=p.parse_args();print(json.dumps(build(a.papers,a.mentions,a.summary,a.output,a.html),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
