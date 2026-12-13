#!/usr/bin/env python3
"""Local-only SplotDB SciFact evidence QUERY demo (not a truth verifier).

Runs a new free-text claim through the existing SciFact 5,183-doc index:
HNSW+BM25 -> RRF -> MedCPT -> detector/full abstract -> stance/selected sentences.
The source SQLite is opened read-only and backed up into a disposable copy.
No gold labels are used or inferred for new claims.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

PROJECT = Path(__file__).resolve().parents[1]
BENCHMARKS = PROJECT / 'benchmarks'
if str(BENCHMARKS) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS))

from benchmark_scifact_end_to_end import (  # noqa: E402
    COLLECTION, EMBED_MODEL, MED_MODEL, choose_device, load_jsonl,
    score_med, score_nli, snapshot_db, verify_nli,
)
from scifact_e2e_common import rrf, select_sentences  # noqa: E402

DEFAULT_DB = Path('runs/scifact_index/splot.db')
DEFAULT_CORPUS = Path('data/scifact_official/data/corpus.jsonl')
DEFAULT_INDEX_CORPUS = Path('data/scifact/corpus.jsonl')  # BEIR file the index was built from
SCIFACT_DOCS = 5183  # informative sanity value only; identity is checked by ids/text/hash
DEFAULT_DETECTOR = Path('runs/scifact_detection_train_20261114_220614/best_model')
DEFAULT_STANCE = Path('runs/scifact_evidence_train_20261114_185020/best_model')
MAX_CLAIM = 1200


def validate_claim(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError('Twierdzenie musi być tekstem.')
    text = value.strip()
    if not 10 <= len(text) <= MAX_CLAIM:
        raise ValueError(f'Twierdzenie musi mieć od 10 do {MAX_CLAIM} znaków.')
    if any(ord(c) < 32 and c not in '\t\n' for c in text):
        raise ValueError('Twierdzenie zawiera niedozwolone znaki sterujące.')
    return text


def choose_prediction(p_evidence: float, stance: list[float] | tuple[float, ...], threshold: float = 0.5) -> dict:
    """Keep forced historical prediction; add *non-calibrated* conflict abstention.

    NLI class order is [REFUTE, SUPPORT, NEUTRAL]. Scores are model outputs,
    not probabilities of scientific truth.
    """
    if not (math.isfinite(p_evidence) and 0 <= p_evidence <= 1 and 0 <= threshold <= 1):
        raise ValueError('Invalid evidence score/threshold')
    if len(stance) != 3 or not all(math.isfinite(float(x)) and 0 <= x <= 1 for x in stance):
        raise ValueError('Invalid NLI scores')
    forced = 'INSUFFICIENT_EVIDENCE' if p_evidence < threshold else ('SUPPORT' if stance[1] >= stance[0] else 'REFUTE')
    if p_evidence < threshold:
        decision, reason = 'INSUFFICIENT_EVIDENCE', 'DETECTOR_BELOW_FIXED_GATE'
    elif stance[2] >= max(stance[0], stance[1]):
        decision, reason = 'UNCERTAIN', 'STANCE_NEUTRAL_DOMINANT'
    else:
        decision, reason = forced, 'MODEL_STANCE_DIRECTION'
    return {'prediction': decision, 'historical_forced_prediction': forced, 'decision_rule': reason}


def result_record(doc: dict, p_evidence: float, stance: list[float], selected_ids: list[int], threshold: float) -> dict:
    decision = choose_prediction(p_evidence, stance, threshold)
    result = {
        'doc_id': str(doc['doc_id']), 'rank': doc['rank'], 'title': doc.get('title', ''),
        'abstract': doc['premise'], 'selected_sentence_ids': selected_ids,
        'selected_text': ' '.join(doc['abstract_sentences'][i] for i in selected_ids),
        'source_collection': COLLECTION,
        'source_annotation_status': 'NOT_ANNOTATED_FOR_AD_HOC_QUERY',
        'reference_label': 'NOT_ANNOTATED',
        'model_prediction_only': True,
        'evidence_score_uncalibrated': round(p_evidence, 6),
        'stance_scores_uncalibrated': {
            'refute': round(float(stance[0]), 6),
            'support': round(float(stance[1]), 6),
            'neutral': round(float(stance[2]), 6),
        },
        **decision,
    }
    return result


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def corpus_index_text(doc: dict) -> str:
    """DB text as written by benchmark_scifact_biomedical.text_for_embedding."""
    abstract = ' '.join(s.strip() for s in doc.get('abstract') or [] if s.strip())
    return '\n'.join(p for p in (str(doc.get('title') or '').strip(), abstract) if p)


def _sample(ids, n: int = 5) -> str:
    ids = sorted(ids, key=lambda x: (len(x), x))
    return ', '.join(ids[:n]) + (f' ... (+{len(ids)-n})' if len(ids) > n else '')


def verify_corpus_identity(db_path: Path, corpus: dict, corpus_path: Path,
                           manifest_path: Path | None = None, index_corpus: Path | None = None,
                           manifest_required: bool = False) -> dict:
    """Corpus <-> index identity: same doc-id set, same text, manifest hashes.

    Read-only on db_path. Raises RuntimeError naming a few offending ids.
    """
    from splotdb.storage import readonly_connection
    with readonly_connection(db_path) as con:
        db_text = {str(i): t for i, t in con.execute(
            'SELECT id, text FROM documents WHERE collection=?', (COLLECTION,))}
    missing, extra = set(corpus) - set(db_text), set(db_text) - set(corpus)
    if missing or extra:
        raise RuntimeError(
            f'corpus.jsonl ({len(corpus)}) i kolekcja {COLLECTION!r} w bazie ({len(db_text)}) '
            f'mają różne zbiory doc_id. Brak w bazie: {len(missing)} [{_sample(missing)}]; '
            f'nadmiarowe w bazie: {len(extra)} [{_sample(extra)}]')
    drift = [i for i in db_text if db_text[i] != corpus_index_text(corpus[i])]
    if drift:
        raise RuntimeError(f'Tekst w bazie różni się od corpus.jsonl dla {len(drift)} '
                           f'dokumentów [{_sample(drift)}]; MedCPT i NLI czytałyby różne treści')
    info = {'documents': len(corpus), 'corpus_sha256': file_sha256(corpus_path),
            'manifest': None, 'index_corpus_sha256': None}
    if manifest_required and (manifest_path is None or not Path(manifest_path).is_file()):
        raise RuntimeError(f'Podany manifest {manifest_path} nie istnieje lub nie jest plikiem')
    if manifest_path is not None and Path(manifest_path).is_file():
        try:
            m = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
        except (ValueError, UnicodeDecodeError) as e:
            raise RuntimeError(f'Manifest {manifest_path} nie jest poprawnym JSON: {e}') from None
        if not isinstance(m, dict):
            raise RuntimeError(f'Manifest {manifest_path} musi być obiektem JSON')
        if 'documents' in m and (isinstance(m['documents'], bool) or not isinstance(m['documents'], int)):
            raise RuntimeError(f'Manifest {manifest_path}: documents musi być liczbą całkowitą, jest {m["documents"]!r}')
        if 'documents' in m and m['documents'] != len(db_text):
            raise RuntimeError(f'Manifest {manifest_path}: documents={m["documents"]}, baza ma {len(db_text)}')
        if m.get('query_corpus_sha256') and m['query_corpus_sha256'] != info['corpus_sha256']:
            raise RuntimeError(f'SHA-256 {corpus_path} nie zgadza się z query_corpus_sha256 w {manifest_path}')
        # corpus_sha256 = file the index was built from (BEIR format). Accept the loaded
        # corpus if it is that same file, else verify the index corpus when available.
        if m.get('corpus_sha256') and m['corpus_sha256'] != info['corpus_sha256']:
            if index_corpus is None or not Path(index_corpus).is_file():
                raise RuntimeError(f'Manifest {manifest_path} wymaga corpus_sha256={m["corpus_sha256"][:12]}..., '
                                   f'a plik korpusu indeksu jest niedostępny (--index-corpus)')
            info['index_corpus_sha256'] = file_sha256(index_corpus)
            if info['index_corpus_sha256'] != m['corpus_sha256']:
                raise RuntimeError(f'SHA-256 {index_corpus} nie zgadza się z corpus_sha256 w {manifest_path}')
        info['manifest'] = str(manifest_path)
    if len(corpus) != SCIFACT_DOCS:
        print(f'UWAGA: {len(corpus)} abstraktów, oficjalny SciFact ma {SCIFACT_DOCS} '
              '(tożsamość korpusu i bazy potwierdzona).', file=sys.stderr)
    return info


class EvidenceEngine:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        if not args.db.is_file() or not args.corpus.is_file():
            raise FileNotFoundError('Brak bazy SciFact lub corpus.jsonl')
        for path in (args.detector, args.stance):
            if not (path / 'config.json').is_file():
                raise FileNotFoundError(f'Brak checkpointu: {path}/config.json')
        items = load_jsonl(args.corpus)
        self.corpus = {str(d['doc_id']): d for d in items}
        if len(self.corpus) != len(items):
            raise RuntimeError(f'Zduplikowane doc_id w {args.corpus}')
        # Only the default manifest location may be absent; an explicitly given path must exist.
        explicit = getattr(args, 'manifest', None)
        manifest = explicit or args.db.parent / 'index_manifest.json'
        self.identity = verify_corpus_identity(args.db, self.corpus, args.corpus, manifest,
                                               getattr(args, 'index_corpus', DEFAULT_INDEX_CORPUS),
                                               manifest_required=explicit is not None)
        self._temp = None
        self.db = None

    def __enter__(self):
        # Snapshot + model initialization once, not once per HTTP query.
        self._temp = tempfile.TemporaryDirectory(prefix='splotdb_live_query_')
        try:
            snapshot = Path(self._temp.name) / 'splot.db'
            snapshot_db(self.args.db, snapshot, expected=len(self.corpus))  # identity verified in __init__
            import torch
            from sentence_transformers import SentenceTransformer
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            from splotdb import SplotDB, embedding_space_id
            self.torch = torch
            self.device = choose_device(torch, self.args.device)
            self.db = SplotDB(snapshot)
            if not self.db.hnsw_status(COLLECTION)['fresh']:
                raise RuntimeError('HNSW indeks jest nieaktualny. Nie uruchamiaj na tym indeksie.')
            print('Ładuję lokalny model embeddingów, MedCPT i dwa modele NLI...', flush=True)
            self.embedder = SentenceTransformer(EMBED_MODEL)
            self.space = embedding_space_id(EMBED_MODEL, self.embedder.get_sentence_embedding_dimension())
            self.medtok = AutoTokenizer.from_pretrained(MED_MODEL)
            self.med = AutoModelForSequenceClassification.from_pretrained(MED_MODEL).to(self.device).eval()
            if self.med.config.num_labels != 1:
                raise ValueError('MedCPT powinien zwracać 1 logit')
            self.dettok = AutoTokenizer.from_pretrained(str(self.args.detector))
            self.det = AutoModelForSequenceClassification.from_pretrained(str(self.args.detector)).to(self.device).eval()
            verify_nli(self.det.config)
            self.stancetok = AutoTokenizer.from_pretrained(str(self.args.stance))
            self.stance = AutoModelForSequenceClassification.from_pretrained(str(self.args.stance)).to(self.device).eval()
            verify_nli(self.stance.config)
            return self
        except Exception:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        if self.db is not None:
            self.db.close()
            self.db = None
        if self._temp is not None:
            self._temp.cleanup()
            self._temp = None

    def query(self, raw_claim: object) -> dict:
        claim = validate_claim(raw_claim)
        vec = self.embedder.encode([claim], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
        vectors = self.db.search_approx(COLLECTION, vec, limit=self.args.pool, ef_search=self.args.ef_search,
                                        embedding_space=self.space)
        keywords = self.db.search_keyword(COLLECTION, claim, limit=self.args.pool)
        candidates = rrf([v['id'] for v in vectors], [v['id'] for v in keywords])[:self.args.rerank_budget]
        text_by_id = {str(x['id']): x['text'] for x in (vectors + keywords)}
        ranked = []
        if candidates:
            scores = score_med(self.med, self.medtok, self.torch, claim,
                               [text_by_id[i] for i in candidates], self.device,
                               self.args.batch_size, self.args.max_length)
            ranked = [str(d) for d, score in sorted(zip(candidates, scores), key=lambda x: (-x[1], x[0]))]
        docs = []
        for rank, doc_id in enumerate(ranked[:self.args.top_docs], 1):
            data = self.corpus.get(doc_id)
            if data is None:
                raise RuntimeError(f'Brak {doc_id} w lokalnym corpus.jsonl')
            sentences = data.get('abstract') or []
            if sentences:
                docs.append({'doc_id':doc_id,'rank':rank,'title':data.get('title',''),
                    'abstract_sentences':sentences,'premise':' '.join(sentences),'claim':claim})
        results = []
        if docs:
            p_det = score_nli(self.det, self.dettok, self.torch, docs, self.device,
                               self.args.batch_size, self.args.max_length)
            sentence_inputs = [{'premise':s,'claim':claim}
                for d in docs for s in d['abstract_sentences'] if s.strip()]
            sentence_scores = score_nli(self.stance,self.stancetok,self.torch,sentence_inputs,
                                        self.device,self.args.batch_size,self.args.max_length)
            idx = 0
            selections = []
            for d in docs:
                nonempty_ids = [i for i,s in enumerate(d['abstract_sentences']) if s.strip()]
                local = sentence_scores[idx:idx+len(nonempty_ids)]
                idx += len(nonempty_ids)
                chosen = select_sentences(local,self.args.sentences)
                selections.append([nonempty_ids[j] for j in chosen])
            chosen_rows = [{'premise':' '.join(d['abstract_sentences'][i] for i in chosen),'claim':claim}
                           for d,chosen in zip(docs,selections)]
            p_stance = score_nli(self.stance,self.stancetok,self.torch,chosen_rows,
                                 self.device,self.args.batch_size,self.args.max_length)
            for d,ps,pn,chosen in zip(docs,p_det,p_stance,selections):
                results.append(result_record(d,float(ps[0]+ps[1]),pn,chosen,self.args.threshold))
        return {
            'query':claim, 'generated_at_utc':datetime.now(timezone.utc).isoformat(),
            'corpus':f'SciFact {len(self.corpus)} local abstracts, static research snapshot',
            'pipeline':f'HNSW+BM25 -> RRF 50/50 -> MedCPT candidates={self.args.rerank_budget} -> top {self.args.top_docs} docs -> detector/full abstract -> stance/top {self.args.sentences} sentences',
            'reference_status':'NOT_ANNOTATED_FOR_AD_HOC_QUERY',
            'claim_truth_status':'NOT_ESTABLISHED',
            'limitations':[
                'Model predictions are not verified scientific facts or clinical recommendations.',
                'These are only papers already present in the local SciFact corpus, not live PubMed.',
                'Source reference labels are unavailable for this new free-text claim.',
                'Evidence and stance scores are uncalibrated; UNCERTAIN is a heuristic conflict state.',
                'A SUPPORT and a REFUTE can both be predicted for different documents; no global claim truth is established.'
            ],
            'results':results,
        }


UI_FILE = Path(__file__).with_name('splotdb_live_query_v01.html')


def server_handler(engine: EvidenceEngine):
    class Handler(BaseHTTPRequestHandler):
        def _json(self, status: int, obj: dict):
            body = json.dumps(obj,ensure_ascii=False,allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/api/health':
                self._json(200, {'status':'ok','corpus_documents':len(engine.corpus),'read_only_source':True})
            elif path == '/':
                body = UI_FILE.read_bytes()
                self.send_response(200)
                self.send_header('Content-Type','text/html; charset=utf-8')
                self.send_header('Cache-Control','no-store')
                self.send_header('X-Content-Type-Options','nosniff')
                self.send_header('Content-Length',str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self._json(404,{'error':'Nie znaleziono ścieżki'})

        def do_POST(self):
            if urlsplit(self.path).path != '/api/query':
                self._json(404,{'error':'Nie znaleziono ścieżki'})
                return
            origin = self.headers.get('Origin','')
            host = self.headers.get('Host','')
            if host.split(':')[0] not in ('127.0.0.1','localhost'):
                self._json(403,{'error':'Serwer działa wyłącznie lokalnie'})
                return
            if origin and origin not in (f'http://{host}',):
                self._json(403,{'error':'Niedozwolone pochodzenie żądania'})
                return
            if self.headers.get('Content-Type','').split(';')[0].strip().lower() != 'application/json':
                self._json(415,{'error':'Wymagany application/json'})
                return
            try:
                size = int(self.headers.get('Content-Length','0'))
                if not 0 < size <= 4096:
                    self._json(413,{'error':'Nieprawidłowy rozmiar żądania'})
                    return
                raw = json.loads(self.rfile.read(size).decode('utf-8'))
                if not isinstance(raw,dict):
                    raise ValueError('Oczekiwano obiektu JSON')
                claim = validate_claim(raw.get('claim'))
            except (ValueError,UnicodeError,json.JSONDecodeError) as exc:
                self._json(400,{'error':str(exc)})
                return
            try:
                self._json(200,engine.query(claim))
            except Exception as exc:
                print('ERROR:',type(exc).__name__,str(exc),file=sys.stderr)
                self._json(500,{'error':'Nie udało się wykonać zapytania; sprawdź log terminala.'})
    return Handler


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--claim',type=str,help='Jedno zapytanie, wynik JSON i podsumowanie w terminalu')
    group.add_argument('--serve',action='store_true',help='Lokalny serwer HTTP z interfejsem, tylko 127.0.0.1')
    group.add_argument('--prepare-only',action='store_true',help='Tylko sprawdź pliki i konfigurację')
    p.add_argument('--db',type=Path,default=DEFAULT_DB)
    p.add_argument('--corpus',type=Path,default=DEFAULT_CORPUS)
    p.add_argument('--manifest',type=Path,help='Manifest indeksu (domyślnie <db>/../index_manifest.json)')
    p.add_argument('--index-corpus',type=Path,default=DEFAULT_INDEX_CORPUS,
                   help='Plik korpusu, z którego zbudowano indeks (sprawdzany z corpus_sha256 manifestu)')
    p.add_argument('--detector',type=Path,default=DEFAULT_DETECTOR)
    p.add_argument('--stance',type=Path,default=DEFAULT_STANCE)
    p.add_argument('--device',choices=['auto','mps','cpu','cuda'],default='auto')
    p.add_argument('--pool',type=int,default=50)
    p.add_argument('--rerank-budget',type=int,default=40)
    p.add_argument('--top-docs',type=int,default=5)
    p.add_argument('--sentences',type=int,default=3)
    p.add_argument('--max-length',type=int,default=256)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--ef-search',type=int,default=128)
    p.add_argument('--threshold',type=float,default=.5,
                   help='Historyczny próg detektora (nie stroić na HealthVer test)')
    p.add_argument('--port',type=int,default=8765)
    p.add_argument('--output',type=Path,help='Plik JSON wyników --claim (domyślnie runs/live_evidence_query_*.json)')
    a = p.parse_args(argv)
    if not 10<=a.pool<=100 or not 10<=a.rerank_budget<=2*a.pool:
        p.error('pool 10..100; rerank-budget 10..2*pool')
    if not 1<=a.top_docs<=10 or not 1<=a.sentences<=10:
        p.error('top-docs/sentences 1..10')
    if a.max_length<64 or a.batch_size<1 or a.ef_search<1 or not 0<=a.threshold<=1:
        p.error('Nieprawidłowe parametry inferencji')
    if not 1024<=a.port<=65535:
        p.error('port 1024..65535')
    if a.claim is not None:
        try: validate_claim(a.claim)
        except ValueError as exc: p.error(str(exc))
    return a


def main(argv=None):
    a = parse_args(argv)
    engine = EvidenceEngine(a)
    if a.prepare_only:
        print(f'OK: baza {a.db}; {len(engine.corpus)} abstraktów (zgodne z bazą); checkpointy: {a.detector}, {a.stance}')
        print('Nie ładowano modeli ani nie zmieniono SQLite.')
        return
    with engine:
        if a.serve:
            host = '127.0.0.1'
            with HTTPServer((host,a.port),server_handler(engine)) as httpd:
                print(f'Otwórz http://{host}:{a.port} | Ctrl+C kończy serwer',flush=True)
                try: httpd.serve_forever()
                except KeyboardInterrupt: pass
        else:
            result = engine.query(a.claim)
            path = a.output or Path('runs') / f'live_evidence_query_{datetime.now():%Y%m%d_%H%M%S}.json'
            if path.exists():
                raise FileExistsError(f'Nie nadpisuję istniejącego pliku: {path}')
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
            print('Twierdzenie:',result['query'])
            for d in result['results']:
                print(f"{d['rank']}. {d['doc_id']} | {d['prediction']} | {d['title'][:95]}")
                print('   ',d['selected_text'][:240])
            print('Źródłowe etykiety: NIEZNANE dla tego nowego twierdzenia.')
            print('Zapisano:',path)

if __name__ == '__main__':
    main()
