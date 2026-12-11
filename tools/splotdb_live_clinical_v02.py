#!/usr/bin/env python3
"""Local Clinical Evidence v0.2: PubMed live query + abstract-level audit.

Needs the earlier SplotDB PubMed pilot files in tools/. No database writes.
Preserves SciFact models and their raw predictions; no fine-tuning.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from http.server import HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from splotdb_clinical_evidence_v02 import annotate_result
from splotdb_live_pubmed_v01 import (PubMedEngine, handler as base_handler,
    DEFAULT_DB, DEFAULT_DETECTOR, DEFAULT_STANCE)
from splotdb_live_evidence_v01 import validate_claim

UI_FILE = Path(__file__).with_name('splotdb_live_clinical_v02.html')


class ClinicalEvidenceEngine(PubMedEngine):
    def query(self, raw_claim):
        response = super().query(raw_claim)
        for i, doc in enumerate(response['results']):
            metadata = self.db.get('pubmed', doc['doc_id']).get('metadata') or {}
            response['results'][i] = annotate_result(response['query'], doc, metadata)
        response['clinical_evidence_version'] = 'v0.2'
        response['limitations'].extend([
            'v0.2 design and outcome signals are unvalidated abstract-only heuristics.',
            'Original model predictions are not overridden; mismatch flags are prompts to review.',
            'Study-group mentions flag possible data reuse, not confirmed duplication or exact trial identity.',
            'Do not add up multiple publications sharing the same trial as independent clinical confirmations.',
        ])
        response['candidate_study_groups'] = sorted({
            group for doc in response['results']
            for group in doc['clinical_evidence_v02']['study_groups_mentioned']
        })
        return response


def ui_handler(engine):
    Parent = base_handler(engine)
    class Handler(Parent):
        def do_GET(self):
            if urlsplit(self.path).path != '/':
                return super().do_GET()
            body = UI_FILE.read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    return Handler


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--prepare-only', action='store_true')
    modes.add_argument('--serve', action='store_true')
    modes.add_argument('--claim', type=str)
    p.add_argument('--db', type=Path, default=DEFAULT_DB)
    p.add_argument('--detector', type=Path, default=DEFAULT_DETECTOR)
    p.add_argument('--stance', type=Path, default=DEFAULT_STANCE)
    p.add_argument('--device', choices=['auto', 'mps', 'cpu', 'cuda'], default='auto')
    p.add_argument('--pool', type=int, default=50)
    p.add_argument('--rerank-budget', type=int, default=40)
    p.add_argument('--top-docs', type=int, default=5)
    p.add_argument('--sentences', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--max-length', type=int, default=256)
    p.add_argument('--ef-search', type=int, default=128)
    p.add_argument('--threshold', type=float, default=.5)
    p.add_argument('--port', type=int, default=8768)
    p.add_argument('--output', type=Path)
    a = p.parse_args(argv)
    if not (10 <= a.pool <= 100 and 10 <= a.rerank_budget <= 2 * a.pool and
            1 <= a.top_docs <= 10 and 1 <= a.sentences <= 10 and
            a.batch_size > 0 and a.max_length >= 64 and a.ef_search >= 1 and
            0 <= a.threshold <= 1 and 1024 <= a.port <= 65535):
        p.error('Invalid configuration')
    if a.claim is not None:
        try: validate_claim(a.claim)
        except ValueError as exc: p.error(str(exc))
    return a


def main(argv=None):
    a = parse_args(argv)
    engine = ClinicalEvidenceEngine(a)
    if a.prepare_only:
        print(f"OK: {engine.stat['documents']} PubMed abstracts; HNSW fresh; source read-only; models present")
        print('No model load or inference performed.')
        return
    with engine:
        if a.serve:
            with HTTPServer(('127.0.0.1', a.port), ui_handler(engine)) as srv:
                print(f'Clinical Evidence v0.2: http://127.0.0.1:{a.port} | Ctrl+C to stop',flush=True)
                try:srv.serve_forever()
                except KeyboardInterrupt:pass
        else:
            data = engine.query(a.claim)
            path = a.output or Path('runs') / f'pubmed_clinical_v02_{datetime.now():%Y%m%d_%H%M%S}.json'
            if path.exists():raise FileExistsError(path)
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
            for row in data['results']:
                ev = row['clinical_evidence_v02']
                print(f"{row['rank']}. PMID {row['pmid']} | model={row['prediction']} | "
                      f"design={ev['design']} | abstract={ev['abstract_outcome_status']} | "
                      f"groups={','.join(ev['study_groups_mentioned']) or '-'}")
                if ev['flags']:print('   flags:', ', '.join(ev['flags']))
            print('Saved:',path)


if __name__=='__main__':main()
