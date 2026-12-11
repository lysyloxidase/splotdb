#!/usr/bin/env python3
"""Fixed edaravone design/outcome regression, split out of the quantitative extractor (unchanged v0.2 logic)."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from splotdb_clinical_evidence_v01 import read_papers
from splotdb_quantitative_evidence_v02 import EXPECTED, URLError, query_local, regression

def audit(papers_path,output,live_check=False):
    if output.exists():raise FileExistsError(output)
    papers=read_papers(papers_path); response=None; status='NOT_REQUESTED'; error=None
    if live_check:
        try:
            response=query_local(); status='COMPLETED'
        except (URLError, TimeoutError, ValueError, OSError, AttributeError) as exc:
            status='FAILED'; error=str(exc)
    try:
        rows=regression(papers,response)
    except (KeyError, TypeError) as exc:
        # A live response that passed the top-level check but lacks per-result fields is reported, not fatal.
        rows=regression(papers); status='FAILED_MALFORMED_RESPONSE'; error=f'{type(exc).__name__}: {exc}'
    summary={'version':'v0.1','source_sha256':hashlib.sha256(papers_path.read_bytes()).hexdigest(),
             'live_check_status':status,'live_check_error':error,'status_counts':{s:sum(r['status']==s for r in rows) for s in sorted({r['status'] for r in rows})},
             'edaravone_regression':rows,'expected_pmids':sorted(EXPECTED),
             'limitations':['Previously inspected development examples; not independent validation.',
                            'PASS compares heuristic design/outcome labels with fixed expectations, not biomedical truth.',
                            'Rows not PASS: '+(', '.join(f"{r['pmid']} {r['status']}" for r in rows if r['status']!='PASS') or 'none')+'.']}
    output.mkdir(parents=True,exist_ok=False)
    if response is not None and status=='COMPLETED':(output/'live_query.json').write_text(json.dumps(response,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--papers',type=Path,default=Path('data/pubmed_pilot/papers.jsonl'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--live-check',action='store_true',help='Use running v0.2 server on localhost:8768')
    a=p.parse_args(); print(json.dumps(audit(a.papers,a.output,a.live_check),ensure_ascii=False,indent=2));print('Saved:',a.output)
if __name__=='__main__':main()
