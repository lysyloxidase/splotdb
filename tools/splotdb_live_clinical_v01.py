#!/usr/bin/env python3
"""Add conservative study-design annotation to the existing local PubMed Live Evidence.

Does not change source DB or model checkpoints. For research only.
"""
from __future__ import annotations
import argparse
import json
from datetime import datetime
from http.server import HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from splotdb_clinical_evidence_v01 import annotate_result
from splotdb_live_pubmed_v01 import (PubMedEngine, handler as base_handler,
    DEFAULT_DB, DEFAULT_DETECTOR, DEFAULT_STANCE)
from splotdb_live_evidence_v01 import validate_claim

UI_FILE = Path(__file__).with_name('splotdb_live_clinical_v01.html')


class ClinicalEvidenceEngine(PubMedEngine):
    def query(self, raw_claim):
        response=super().query(raw_claim)
        for i,item in enumerate(response['results']):
            # Read only the temporary SQLite backup, never the user's source DB.
            paper=self.db.get('pubmed',item['doc_id'])
            response['results'][i]=annotate_result(response['query'],item,paper.get('metadata') or {})
        response['clinical_metadata_policy']='PubMed publication types first; title/abstract heuristics labelled as such'
        response['limitations'] += [
            'Study design is not a GRADE rating, efficacy assessment, or proof of causality.',
            'Review articles may repeat the same primary studies; do not count each review as independent confirmation.',
            'Clinical efficacy and cure endpoints cannot be validated by publication type alone.',
        ]
        return response


def clinical_handler(engine):
    Parent=base_handler(engine)
    class Handler(Parent):
        def do_GET(self):
            if urlsplit(self.path).path != '/':
                return super().do_GET()
            body=UI_FILE.read_bytes()
            self.send_response(200)
            self.send_header('Content-Type','text/html; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    return Handler


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    grp=p.add_mutually_exclusive_group(required=True)
    grp.add_argument('--serve',action='store_true')
    grp.add_argument('--claim',type=str)
    grp.add_argument('--prepare-only',action='store_true')
    p.add_argument('--db',type=Path,default=DEFAULT_DB)
    p.add_argument('--detector',type=Path,default=DEFAULT_DETECTOR)
    p.add_argument('--stance',type=Path,default=DEFAULT_STANCE)
    p.add_argument('--device',choices=['auto','mps','cpu','cuda'],default='auto')
    p.add_argument('--pool',type=int,default=50)
    p.add_argument('--rerank-budget',type=int,default=40)
    p.add_argument('--top-docs',type=int,default=5)
    p.add_argument('--sentences',type=int,default=3)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--max-length',type=int,default=256)
    p.add_argument('--ef-search',type=int,default=128)
    p.add_argument('--threshold',type=float,default=.5)
    p.add_argument('--port',type=int,default=8767)
    p.add_argument('--output',type=Path)
    a=p.parse_args(argv)
    if not (10<=a.pool<=100 and 10<=a.rerank_budget<=2*a.pool and
            1<=a.top_docs<=10 and 1<=a.sentences<=10 and
            a.batch_size>0 and a.max_length>=64 and a.ef_search>=1 and
            0<=a.threshold<=1 and 1024<=a.port<=65535):
        p.error('Invalid configuration')
    if a.claim is not None:
        try: validate_claim(a.claim)
        except ValueError as exc: p.error(str(exc))
    return a


def main(argv=None):
    a=parse_args(argv)
    engine=ClinicalEvidenceEngine(a)
    if a.prepare_only:
        print(f'OK: {engine.stat["documents"]} indexed abstracts; HNSW fresh; source readonly; model checkpoints present')
        print('No model inference or DB writes. Publication-type descriptors can be audited offline.')
        return
    with engine:
        if a.serve:
            with HTTPServer(('127.0.0.1',a.port),clinical_handler(engine)) as srv:
                print(f'Clinical evidence pilot: http://127.0.0.1:{a.port} | Ctrl+C to stop',flush=True)
                try:srv.serve_forever()
                except KeyboardInterrupt:pass
        else:
            response=engine.query(a.claim)
            target=a.output or Path('runs')/f'pubmed_clinical_query_{datetime.now():%Y%m%d_%H%M%S}.json'
            if target.exists():raise FileExistsError(target)
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text(json.dumps(response,ensure_ascii=False,indent=2),encoding='utf-8')
            for x in response['results']:
                desc=x['clinical_evidence']
                print(f'{x["rank"]}. PMID:{x["pmid"]} | {x["prediction"]} | {desc["design"]} ({desc["design_basis"]})')
                if desc['flags']:print('   ', ', '.join(desc['flags']))
            print('Saved:',target)

if __name__=='__main__':main()
