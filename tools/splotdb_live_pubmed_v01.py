#!/usr/bin/env python3
"""Local PubMed pilot evidence interface; free-text predictions are NOT verified facts.

Uses separate indexed PubMed pilot DB and read-only snapshot, old SciFact models.
"""
from __future__ import annotations
import argparse
import json
import sys
import tempfile
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

PROJECT = Path(__file__).resolve().parents[1]
BENCHMARKS = PROJECT / 'benchmarks'
if str(BENCHMARKS) not in sys.path:sys.path.insert(0,str(BENCHMARKS))

from benchmark_scifact_end_to_end import (EMBED_MODEL, MED_MODEL, choose_device,
    score_med, score_nli, verify_nli)
from scifact_e2e_common import rrf, select_sentences
from splotdb_live_evidence_v01 import choose_prediction, validate_claim
from splotdb_pubmed_ingest_v01 import (COLLECTION, DEFAULT_DB, EMBED_MODEL as INDEX_EMBED_MODEL,
    inspect_db, split_sentences)

DEFAULT_DETECTOR = Path('runs/scifact_detection_train_20261114_220614/best_model')
DEFAULT_STANCE = Path('runs/scifact_evidence_train_20261114_185020/best_model')
UI_FILE = Path(__file__).with_name('splotdb_live_pubmed_v01.html')


def snapshot(source, target):
    """Never construct SplotDB on the user's source: its constructor may alter schema."""
    from splotdb.storage import sqlite_snapshot
    sqlite_snapshot(source, target)


class PubMedEngine:
    def __init__(self,args):
        self.args=args
        stat=inspect_db(args.db)
        if not stat['documents'] or not stat['hnsw_fresh']:
            raise RuntimeError('The PubMed pilot index is empty or HNSW is stale; run index again')
        if stat['embedding_model']!=EMBED_MODEL or stat['embedding_model']!=INDEX_EMBED_MODEL:
            raise RuntimeError('Embedding model mismatch with indexed PubMed vectors')
        for path in (args.detector,args.stance):
            if not (path/'config.json').is_file():
                raise FileNotFoundError(f'Missing checkpoint: {path}/config.json')
        self.stat=stat; self._temp=None; self.db=None

    def __enter__(self):
        self._temp=tempfile.TemporaryDirectory(prefix='splotdb_pubmed_live_')
        try:
            snap=Path(self._temp.name)/'splot.db'
            snapshot(self.args.db,snap)
            import torch
            from sentence_transformers import SentenceTransformer
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            from splotdb import SplotDB, embedding_space_id
            self.torch=torch
            self.device=choose_device(torch,self.args.device)
            self.db=SplotDB(snap)
            if not self.db.hnsw_status(COLLECTION)['fresh']:
                raise RuntimeError('Snapshot has stale HNSW index')
            print('Loading embeddings, MedCPT, detector and stance models...',flush=True)
            self.embedder=SentenceTransformer(EMBED_MODEL)
            self.space=embedding_space_id(EMBED_MODEL,self.embedder.get_sentence_embedding_dimension())
            self.medtok=AutoTokenizer.from_pretrained(MED_MODEL)
            self.med=AutoModelForSequenceClassification.from_pretrained(MED_MODEL).to(self.device).eval()
            if self.med.config.num_labels!=1:raise ValueError('MedCPT should produce exactly one score')
            self.dettok=AutoTokenizer.from_pretrained(str(self.args.detector))
            self.det=AutoModelForSequenceClassification.from_pretrained(str(self.args.detector)).to(self.device).eval()
            verify_nli(self.det.config)
            self.stancetok=AutoTokenizer.from_pretrained(str(self.args.stance))
            self.stance=AutoModelForSequenceClassification.from_pretrained(str(self.args.stance)).to(self.device).eval()
            verify_nli(self.stance.config)
            return self
        except Exception:
            self.__exit__(None,None,None)
            raise

    def __exit__(self,*_):
        if self.db is not None:
            self.db.close();self.db=None
        if self._temp is not None:
            self._temp.cleanup();self._temp=None

    def query(self,raw_claim):
        claim=validate_claim(raw_claim)
        vec=self.embedder.encode([claim],normalize_embeddings=True,show_progress_bar=False)[0].tolist()
        vectors=self.db.search_approx(COLLECTION,vec,limit=self.args.pool,ef_search=self.args.ef_search,embedding_space=self.space)
        keywords=self.db.search_keyword(COLLECTION,claim,limit=self.args.pool)
        candidates=rrf([v['id'] for v in vectors],[v['id'] for v in keywords])[:self.args.rerank_budget]
        text_by_id={str(v['id']):v['text'] for v in vectors+keywords}
        ranked=[]
        if candidates:
            scores=score_med(self.med,self.medtok,self.torch,claim,
                [text_by_id[i] for i in candidates],self.device,self.args.batch_size,self.args.max_length)
            ranked=[doc for doc,score in sorted(zip(candidates,scores),key=lambda x:(-x[1],x[0]))]
        docs=[]
        for rank,doc_id in enumerate(ranked[:self.args.top_docs],1):
            source=self.db.get(COLLECTION,doc_id)
            metadata=source['metadata']
            abstract=str(metadata.get('abstract') or '').strip()
            if not abstract:continue
            sentences=split_sentences(abstract)
            if not sentences:continue
            docs.append({'doc_id':doc_id,'rank':rank,'metadata':metadata,
                'premise':abstract,'claim':claim,'abstract_sentences':sentences})
        results=[]
        if docs:
            detector=score_nli(self.det,self.dettok,self.torch,docs,self.device,
                self.args.batch_size,self.args.max_length)
            rows=[{'premise':sent,'claim':claim} for d in docs for sent in d['abstract_sentences']]
            scores=score_nli(self.stance,self.stancetok,self.torch,rows,self.device,
                self.args.batch_size,self.args.max_length)
            offset=0;selections=[]
            for d in docs:
                n=len(d['abstract_sentences'])
                selections.append(select_sentences(scores[offset:offset+n],self.args.sentences))
                offset+=n
            snippets=[{'premise':' '.join(d['abstract_sentences'][i] for i in ids),'claim':claim}
                for d,ids in zip(docs,selections)]
            stance=score_nli(self.stance,self.stancetok,self.torch,snippets,self.device,
                             self.args.batch_size,self.args.max_length)
            for doc,p_det,p_stance,ids in zip(docs,detector,stance,selections):
                meta=doc['metadata']; p_e=float(p_det[0]+p_det[1])
                prediction=choose_prediction(p_e,p_stance,self.args.threshold)
                results.append({'doc_id':doc['doc_id'],'rank':doc['rank'],
                    'pmid':str(meta.get('pmid','')),'title':str(meta.get('title','')),
                    'journal':meta.get('journal'),'publication_year':meta.get('publication_year'),
                    'doi':meta.get('doi'),'source_url':meta.get('source_url'),
                    'retrieved_at_utc':meta.get('retrieved_at_utc'),
                    'source_refresh':meta.get('source_refresh'),
                    'abstract':doc['premise'],'selected_sentence_ids':ids,
                    'selected_text':' '.join(doc['abstract_sentences'][i] for i in ids),
                    'source':'PubMed','source_collection':COLLECTION,
                    'source_annotation_status':'NOT_ANNOTATED',
                    'reference_label':'NOT_ANNOTATED',
                    'model_prediction_only':True,
                    'retraction_flag':bool(meta.get('retraction_flag',False)),
                    'evidence_score_uncalibrated':round(p_e,6),
                    'stance_scores_uncalibrated':{
                        'refute':round(float(p_stance[0]),6),
                        'support':round(float(p_stance[1]),6),
                        'neutral':round(float(p_stance[2]),6)},**prediction})
        return {'query':claim,'generated_at_utc':datetime.now(timezone.utc).isoformat(),
            'corpus':f'PubMed pilot local snapshot: {self.stat["documents"]} abstract records (not full PubMed)',
            'claim_truth_status':'NOT_ESTABLISHED','reference_status':'NOT_ANNOTATED',
            'pipeline':f'HNSW+BM25 -> RRF -> MedCPT ({self.args.rerank_budget}) -> {self.args.top_docs} docs -> detector + stance',
            'limitations':[
                'This is a local partial PubMed snapshot; it is not a real-time search of all PubMed.',
                'Predictions are research model outputs, not verified biomedical facts.',
                'No gold annotations exist for new ad-hoc claims.',
                'Model scores and UNCERTAIN are uncalibrated; lack of evidence in this sample does not imply falsehood.',
                'The abstract does not substitute for full-text evidence; verify retractions and publication status.'
            ],'results':results}


def handler(engine):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self,status,obj):
            data=json.dumps(obj,ensure_ascii=False,allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers();self.wfile.write(data)
        def do_GET(self):
            path=urlsplit(self.path).path
            if path=='/api/health':
                self.send_json(200,{'status':'ok','corpus':'pubmed','documents':engine.stat['documents'],'read_only_source':True})
            elif path=='/':
                body=UI_FILE.read_bytes()
                self.send_response(200)
                self.send_header('Content-Type','text/html; charset=utf-8')
                self.send_header('Cache-Control','no-store')
                self.send_header('X-Content-Type-Options','nosniff')
                self.send_header('Content-Length',str(len(body)))
                self.end_headers();self.wfile.write(body)
            else:self.send_json(404,{'error':'Not found'})
        def do_POST(self):
            if urlsplit(self.path).path!='/api/query':return self.send_json(404,{'error':'Not found'})
            host=self.headers.get('Host','');origin=self.headers.get('Origin','')
            if host.split(':')[0] not in ('127.0.0.1','localhost') or (origin and origin!=f'http://{host}'):
                return self.send_json(403,{'error':'Local requests only'})
            if self.headers.get('Content-Type','').split(';')[0].lower().strip()!='application/json':
                return self.send_json(415,{'error':'Required application/json'})
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=4096:return self.send_json(413,{'error':'Invalid size'})
                payload=json.loads(self.rfile.read(n).decode('utf-8'))
                if not isinstance(payload,dict):raise ValueError('Expected JSON object')
                claim=validate_claim(payload.get('claim'))
            except (ValueError,UnicodeError,json.JSONDecodeError) as ex:
                return self.send_json(400,{'error':str(ex)})
            try:self.send_json(200,engine.query(claim))
            except Exception as ex:
                print('Query error:',type(ex).__name__,str(ex),file=sys.stderr)
                self.send_json(500,{'error':'Query failed; inspect local terminal logs'})
    return Handler


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--serve',action='store_true')
    mode.add_argument('--claim',type=str)
    mode.add_argument('--prepare-only',action='store_true')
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
    p.add_argument('--port',type=int,default=8766)
    p.add_argument('--output',type=Path)
    a=p.parse_args(argv)
    if not (10<=a.pool<=100 and 10<=a.rerank_budget<=2*a.pool
            and 1<=a.top_docs<=10 and 1<=a.sentences<=10
            and a.batch_size>0 and a.max_length>=64 and a.ef_search>=1
            and 0<=a.threshold<=1 and 1024<=a.port<=65535):
        p.error('Invalid configuration')
    if a.claim is not None:
        try: validate_claim(a.claim)
        except ValueError as exc: p.error(str(exc))
    engine=PubMedEngine(a)
    if a.prepare_only:
        print(f'OK: {engine.stat["documents"]} PubMed abstracts; fresh HNSW; local checkpoints found; no model loading or DB writes')
        return
    with engine:
        if a.serve:
            with HTTPServer(('127.0.0.1',a.port),handler(engine)) as srv:
                print(f'PubMed pilot: http://127.0.0.1:{a.port}  | Ctrl+C to stop',flush=True)
                try:srv.serve_forever()
                except KeyboardInterrupt:pass
        else:
            response=engine.query(a.claim)
            outfile=a.output or Path('runs')/f'pubmed_pilot_query_{datetime.now():%Y%m%d_%H%M%S}.json'
            if outfile.exists():raise FileExistsError(outfile)
            outfile.parent.mkdir(parents=True,exist_ok=True)
            outfile.write_text(json.dumps(response,indent=2,ensure_ascii=False),encoding='utf-8')
            for item in response['results']:
                print(f"{item['rank']}. {item['doc_id']} | {item['prediction']} | {item['title'][:100]}")
            print('Results are predictions, not established scientific facts. Saved:',outfile)


if __name__=='__main__':main()
