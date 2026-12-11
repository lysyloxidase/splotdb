#!/usr/bin/env python3
"""Extract explicit numeric mentions, not linked effect estimates or clinical verdicts."""
from __future__ import annotations
import argparse, csv, hashlib, json, re, math
from collections import Counter
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import URLError
from splotdb_clinical_evidence_v01 import read_papers
from splotdb_clinical_evidence_v02 import sections, infer_design, extract_outcome, parent_study

CLAIM = 'Edaravone slows functional decline in patients with amyotrophic lateral sclerosis.'
NUM = r'[+\-−–]?(?:\d+(?:[.·]\d+)?|[.·]\d+)(?:[eE][+\-]?\d+)?'
PATTERNS = {
    'P_VALUE': re.compile(r'(?<!\w)p(?:\s*[- ]?value)?\s*(?P<op><\s*or\s*=|>\s*or\s*=|<=|>=|≤|≥|=|<|>|:)\s*(?P<value>'+NUM+r')(?![\w·]|\.\d)', re.I),
    'CONFIDENCE_INTERVAL': re.compile(r'(?P<level>\d{2}(?:[.·]\d+)?)\s*%\s*(?:CI|confidence interval)(?:\s*[\[(]CI[\])])?\s*[:=,]?\s*[\[(]?\s*(?P<lower>'+NUM+r')\s*(?:to|[–—,-])\s*(?P<upper>'+NUM+r')(?![\w·]|\.\d)', re.I),
    'EFFECT_ESTIMATE': re.compile(r'(?<!\w)(?P<measure>adjusted hazard ratio|hazard ratio|odds ratio|risk ratio|relative risk|standardized mean difference|least[- ]squares mean difference|mean difference|aHR|HR|OR|RR|SMD|MD)(?:\s*[\[(](?:aHR|HR|OR|RR|SMD|MD)[\])])?\s*(?:between groups\s+)?(?:was\s+|[:=]\s*)?\s*(?P<value>'+NUM+r')(?![\w·]|\.\d)', re.I),
    'SAMPLE_SIZE_MENTION': re.compile(r'(?<!\w)(?:n\s*=\s*(?P<n>\d+(?:,\d{3})*)|(?P<count>\d+(?:,\d{3})*)\s+(?P<unit>patients|participants|subjects|individuals|mice|rats|people)\b)', re.I),
}
# Do not interpret OR (ordinary conjunction), MD or RR without an explicit assignment.
AMBIGUOUS = {'or','rr','md','hr','smd','ahr'}

def numeric(s):
    return float(s.replace('·','.').replace('−','-').replace('–','-'))

def extract(paper):
    rows=[]
    for i,(section,content) in enumerate(sections(paper)):
        section=section or 'UNSTRUCTURED'
        for kind,pattern in PATTERNS.items():
            for m in pattern.finditer(content):
                g=m.groupdict(); flags=[]; val={}; kind_out=kind
                if kind=='P_VALUE':
                    value=numeric(g['value'])
                    if not 0<=value<=1: continue
                    op=re.sub(r'\s+','',g['op'].lower()).replace('<or=','<=').replace('>or=','>=')
                    val={'value':value,'operator':op}
                elif kind=='CONFIDENCE_INTERVAL':
                    level,lo,hi=map(numeric,(g['level'],g['lower'],g['upper']))
                    if not 0<level<100 or not all(map(math.isfinite,(lo,hi))): continue
                    val={'level_percent':level,'first_bound':lo,'second_bound':hi}
                    if lo>hi: flags.append('BOUNDS_REVERSED_IN_SOURCE_OR_PARSE_REVIEW')
                elif kind=='EFFECT_ESTIMATE':
                    if g['measure'].lower() in AMBIGUOUS:
                        if g['measure'] not in {'OR','RR','MD','HR','SMD','aHR','AHR'} or not re.search(r'[:=]',m.group()): continue
                    value=numeric(g['value'])
                    if not math.isfinite(value): continue
                    val={'measure_as_written':g['measure'],'value':value}
                else:
                    prefix=content[max(0,m.start()-80):m.start()]
                    # Do not parse a gene/protein identifier or a trial identifier as a count.
                    if g['count'] and (re.search(r'[A-Za-z0-9][-‐‑–−]$',prefix) or re.search(r'\b(?:study|trial|phase)\s+(?:no\.?\s*)?$',prefix,re.I)): continue
                    val={'count':int((g['n'] or g['count']).replace(',','')),'unit':g['unit'] or 'UNSPECIFIED'}
                    if g['n']:
                        flags.append('COUNT_ENTITY_UNVERIFIED')
                        if re.search(r'\b(?:compound|chemical|drug|molecule|variant)\s+librar(?:y|ies)\s*\(\s*$',prefix,re.I):
                            kind_out='NON_PARTICIPANT_COUNT'
                            flags.append('NON_PARTICIPANT_ENTITY_CONTEXT')
                        else: kind_out=kind
                    else: kind_out=kind
                context=content[max(0,m.start()-220):min(len(content),m.end()+220)]
                rows.append({'pmid':str(paper['pmid']),'section':section,'section_index':i,
                             'start_in_normalized_section':m.start(),'end_in_normalized_section':m.end(),
                             'kind':kind_out,'raw':m.group(),'parsed':val,'context':context,
                             'section_sha256':hashlib.sha256(content.encode()).hexdigest(),
                             'scope':'RESULTS_SECTION' if section in ('RESULTS','FINDINGS') else 'OTHER_OR_UNKNOWN_SECTION',
                             'endpoint_link':'NOT_VERIFIED','flags':flags})
    return sorted(rows,key=lambda r:(r['section_index'],r['start_in_normalized_section'],r['kind']))

EXPECTED={'28522181':('RANDOMIZED_CONTROLLED_TRIAL','BENEFIT_REPORTED'),
          '35006266':('OBSERVATIONAL_STUDY','NO_DEMONSTRATED_BENEFIT'),
          '41653003':('POST_HOC_OR_SECONDARY_ANALYSIS','BENEFIT_REPORTED')}

def regression(papers, response=None):
    by_id={str(p['pmid']):p for p in papers}
    result=[]
    live={str(r['pmid']):r for r in response['results']} if response is not None else {}
    for pmid,(design,outcome) in EXPECTED.items():
        p=by_id.get(pmid)
        if p is None:
            result.append({'pmid':pmid,'status':'MISSING_IN_CORPUS'});continue
        d=infer_design(p); o=extract_outcome(p); actual=(d['design'],o['abstract_outcome_status'])
        row={'pmid':pmid,'status':'PASS' if actual==(design,outcome) else 'REVIEW',
             'design':actual[0],'outcome':actual[1], 'expected_design':design,'expected_outcome':outcome,
             'trial_mentions':parent_study(p)['study_groups_mentioned'], 'live_status':'NOT_REQUESTED'}
        if response is not None:
            r=live.get(pmid)
            row['live_status']='NOT_RETRIEVED' if r is None else 'RETRIEVED'
            if r is not None:
                ev=r['clinical_evidence_v02']; pred=r.get('prediction')
                flag={'35006266':('SUPPORT','POSSIBLE_MODEL_SUPPORT_OUTCOME_MISMATCH'), '41653003':('REFUTE','POSSIBLE_MODEL_REFUTE_OUTCOME_MISMATCH')}.get(pmid)
                check='NOT_APPLICABLE' if not flag or pred!=flag[0] else ('PASS' if flag[1] in ev['flags'] else 'REVIEW')
                row.update(live_prediction=pred,live_flags=ev['flags'],live_mismatch_check=check,
                           live_design_outcome_check='PASS' if (ev['design'],ev['abstract_outcome_status'])==(design,outcome) else 'REVIEW')
        result.append(row)
    return result

def query_local():
    request=Request('http://127.0.0.1:8768/api/query', data=json.dumps({'claim':CLAIM}).encode(), headers={'Content-Type':'application/json'})
    with build_opener(ProxyHandler({})).open(request,timeout=60) as f:
        response=json.loads(f.read(10_000_001))
    if response.get('clinical_evidence_version')!='v0.2' or response.get('query')!=CLAIM or not isinstance(response.get('results'),list):
        raise ValueError('Unexpected response: expected Clinical Evidence v0.2 and fixed claim')
    return response

def audit(papers_path,output,live_check=False):
    if output.exists(): raise FileExistsError(output)
    papers=read_papers(papers_path)
    if not papers: raise ValueError('No papers')
    response=None
    live_status='NOT_REQUESTED'
    live_error=None
    if live_check:
        try:
            response=query_local()
            live_status='COMPLETED'
        except (URLError, TimeoutError, ValueError, OSError) as exc:
            live_status='FAILED_OFFLINE_EXTRACTION_CONTINUED'
            live_error=str(exc)
    rows=[row for paper in papers for row in extract(paper)]
    by_kind=Counter(r['kind'] for r in rows)
    summary={'version':'v0.2','live_check_status':live_status,'live_check_error':live_error,'papers':len(papers),'papers_with_numeric_mentions':len({r['pmid'] for r in rows}),
             'mentions_by_kind':dict(by_kind),'results_section_mentions':sum(r['scope']=='RESULTS_SECTION' for r in rows),
             'source_sha256':hashlib.sha256(papers_path.read_bytes()).hexdigest(),
             'edaravone_regression':regression(papers,response),
             'limitations':['Regex-based extraction of numeric mentions only; no verified PICO or effect linking.',
                            'Sample counts may refer to subgroups, screened patients, other studies or non-participant entities. Unspecified n counts are flagged.',
                            'Background and review mentions are not independent trial outcomes.',
                            'Unmatched numbers do not establish absence of data. No claim truth or significance inference.',
                            'Edaravone checks use previously inspected examples; not independent validation.']}
    output.mkdir(parents=True,exist_ok=False)
    with (output/'numeric_mentions.jsonl').open('w',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    with (output/'numeric_mentions.csv').open('w',encoding='utf-8',newline='') as f:
        fields=['pmid','section','kind','raw','parsed','scope','endpoint_link','flags','context']
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader()
        for r in rows:
            # Neutralize spreadsheet formulas, preserve exact text in JSONL.
            clean={k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()}
            w.writerow({k:("'"+v if isinstance(v,str) and v.startswith(('=','+','-','@','\t','\r')) else v) for k,v in clean.items()})
    if response is not None:(output/'live_query.json').write_text(json.dumps(response,ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--papers',type=Path,default=Path('data/pubmed_pilot/papers.jsonl'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--live-check',action='store_true',help='Use running v0.2 server on localhost:8768')
    a=p.parse_args(); print(json.dumps(audit(a.papers,a.output,a.live_check),ensure_ascii=False,indent=2));print('Saved:',a.output)
if __name__=='__main__':main()
