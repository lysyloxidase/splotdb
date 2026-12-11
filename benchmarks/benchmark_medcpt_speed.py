"""SplotDB MedCPT latency/quality microbenchmark on BEIR SciFact.

READ-ONLY with respect to stored documents and indexes. Uses the same candidate
retriever for every profile; compares direct reranking of 40 candidates with
batch_size and max_length variations. Data remain on user's Mac.

Run from the splotdb_project root:
    python benchmarks/benchmark_medcpt_speed.py --queries 12
    python benchmarks/benchmark_medcpt_speed.py --queries 30 --repeats 2

Notes: exploratory; SciFact/test has been used during SplotDB development.
Do not treat selected performance settings as externally validated.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sqlite3
from contextlib import closing
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

DATA = Path('data/scifact')
RUNS = Path('runs')
COLLECTION = 'scifact'
EMBEDDER = 'sentence-transformers/all-MiniLM-L6-v2'
RERANKER = 'ncbi/MedCPT-Cross-Encoder'
RRF_K = 60
TOP_K = 10


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def load_queries_and_labels():
    queries = {str(r['_id']): r['text'] for r in read_jsonl(DATA / 'queries.jsonl')}
    qrels = defaultdict(dict)
    with (DATA / 'qrels' / 'test.tsv').open(encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            qrels[str(r['query-id'])][str(r['corpus-id'])] = int(r['score'])
    ids = sorted(set(queries).intersection(qrels), key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else s))
    if len(ids) != 300:
        raise RuntimeError(f'Expected 300 SciFact test claims, found {len(ids)}')
    return queries, qrels, ids


def find_db():
    matches = []
    for path in RUNS.glob('**/splot.db'):
        try:
            uri = path.resolve().as_uri() + '?mode=ro'
            with closing(sqlite3.connect(uri, uri=True)) as conn:
                count = conn.execute(
                    'SELECT COUNT(*) FROM documents WHERE collection=?', (COLLECTION,)
                ).fetchone()[0]
                if count == 5183:
                    matches.append((path.stat().st_mtime, path))
        except (sqlite3.Error, OSError):
            pass
    if not matches:
        raise FileNotFoundError('SciFact DB with 5183 documents not found under runs/**/splot.db')
    return max(matches)[1]


def rrf(vector_ids, lexical_ids):
    scores = defaultdict(float)
    for ranked in (vector_ids, lexical_ids):
        for pos, doc_id in enumerate(ranked, 1):
            scores[doc_id] += 0.5 / (RRF_K + pos)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))


def ndcg_at_10(ranked, labels):
    dcg = sum((2 ** labels.get(doc, 0) - 1) / math.log2(i + 2)
              for i, doc in enumerate(ranked[:TOP_K]))
    ideal = sorted((v for v in labels.values() if v > 0), reverse=True)[:TOP_K]
    idcg = sum((2 ** v - 1) / math.log2(i + 2) for i, v in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def recall_at_10(ranked, labels):
    relevant = {doc for doc, grade in labels.items() if grade > 0}
    return len(relevant.intersection(ranked[:TOP_K])) / len(relevant) if relevant else 0.0


def pct(data, percent):
    values = sorted(data)
    return values[max(0, min(len(values) - 1, math.ceil(len(values) * percent / 100) - 1))]


def sync_device(torch, device):
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize()


def score_docs(model, tokenizer, torch, device, query, texts, batch_size, max_length):
    scores = []
    tokenize_s = 0.0
    inference_s = 0.0
    for start in range(0, len(texts), batch_size):
        chunk = texts[start:start + batch_size]
        t0 = time.perf_counter()
        encoded = tokenizer(
            [query] * len(chunk), chunk, padding=True, truncation=True,
            max_length=max_length, return_tensors='pt'
        )
        features = {key: value.to(device) for key, value in encoded.items()}
        sync_device(torch, device)
        tokenize_s += time.perf_counter() - t0
        t1 = time.perf_counter()
        with torch.inference_mode():
            logits = model(**features).logits.reshape(-1)
        values = logits.detach().cpu().tolist()
        sync_device(torch, device)
        inference_s += time.perf_counter() - t1
        scores.extend(float(v) for v in values)
    return scores, tokenize_s * 1000, inference_s * 1000


def save_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queries', type=int, default=20)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--pool', type=int, default=50)
    parser.add_argument('--budget', type=int, default=40)
    parser.add_argument('--ef-search', type=int, default=128)
    parser.add_argument('--profiles', default='512:8,512:16,256:8,256:16',
                        help='Comma-separated max_length:batch_size profiles')
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps'], default='auto')
    args = parser.parse_args()
    if not 1 <= args.queries <= 300 or args.repeats not in range(1, 6):
        parser.error('queries must be 1..300 and repeats must be 1..5')
    if not 10 <= args.budget <= 100 or not 10 <= args.pool <= 100 or args.ef_search < 1:
        parser.error('budget and pool must be 10..100, ef-search positive')
    try:
        profiles = [tuple(int(y) for y in x.split(':')) for x in args.profiles.split(',')]
        if any(len(p) != 2 or not 64 <= p[0] <= 512 or not 1 <= p[1] <= 32 for p in profiles):
            raise ValueError()
    except (ValueError, TypeError):
        parser.error('profiles must look like 512:8,512:16,256:8,256:16')
    if not profiles or len(profiles) != len(set(profiles)):
        parser.error('profiles must be nonempty and unique')

    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from splotdb import SplotDB
    import torch

    queries, qrels, ids = load_queries_and_labels()
    rng = random.Random(args.seed)
    sampled = sorted(rng.sample(ids, args.queries), key=lambda s: int(s) if s.isdigit() else s)
    path = find_db()
    device_name = ('mps' if torch.backends.mps.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device_name == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable, use --device cpu')
    device = torch.device(device_name)
    print(f'SplotDB: {path} | sample={len(sampled)}/300 | budget={args.budget} | device={device_name}', flush=True)

    embedder = SentenceTransformer(EMBEDDER)
    vectors = embedder.encode([queries[qid] for qid in sampled],
                              batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    candidates = {}
    with SplotDB(str(path)) as db:
        if not db.hnsw_status(COLLECTION)['fresh']:
            raise RuntimeError('HNSW index stale: no benchmark run')
        for qid, vector in zip(sampled, vectors):
            vec_results = db.search_approx(COLLECTION, vector.tolist(), limit=args.pool,
                                           ef_search=args.ef_search)
            lex_results = db.search_keyword(COLLECTION, queries[qid], limit=args.pool)
            ranked = rrf([r['id'] for r in vec_results], [r['id'] for r in lex_results])
            docs = {r['id']: r['text'] for r in vec_results + lex_results}
            ranked = ranked[:args.budget]
            candidates[qid] = (ranked, [docs[d] for d in ranked])

    tokenizer = AutoTokenizer.from_pretrained(RERANKER)
    model = AutoModelForSequenceClassification.from_pretrained(RERANKER).to(device).eval()
    if getattr(model.config, 'num_labels', None) != 1:
        raise RuntimeError('Expected single-score MedCPT cross-encoder')
    out = RUNS / ('scifact_speed_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'experiment.json').write_text(json.dumps({
        'dataset': 'BEIR/SciFact/test (exploratory)',
        'sampled_ids': sampled, 'db': str(path), 'embedding_model': EMBEDDER,
        'reranker': RERANKER, 'profiles': profiles, 'repeats': args.repeats,
        'pool': args.pool, 'budget': args.budget, 'seed': args.seed,
        'device': device_name,
        'note': 'Gold labels not used to retrieve/order candidates. Quality on already-explored test set.',
    }, indent=2, ensure_ascii=False), encoding='utf-8')

    # Warm the model once before timing any profile, including GPU/MPS setup costs.
    first_id = sampled[0]
    first_docs = candidates[first_id][1][:min(2, len(candidates[first_id][1]))]
    score_docs(model, tokenizer, torch, device, queries[first_id], first_docs, 2, 256)

    rows = []
    profile_order = profiles.copy()
    for repeat in range(args.repeats):
        random.Random(args.seed + 100 + repeat).shuffle(profile_order)
        for max_length, batch_size in profile_order:
            print(f'Repeat {repeat+1}/{args.repeats}: max_length={max_length}, batch_size={batch_size}', flush=True)
            for i, qid in enumerate(sampled, 1):
                ids_for_query, texts = candidates[qid]
                sync_device(torch, device)
                t0 = time.perf_counter()
                scores, tokenizer_ms, inference_ms = score_docs(
                    model, tokenizer, torch, device, queries[qid], texts, batch_size, max_length
                )
                sync_device(torch, device)
                total_ms = (time.perf_counter() - t0) * 1000
                ordered = [doc for doc, _ in sorted(zip(ids_for_query, scores),
                           key=lambda x: (-x[1], x[0]))]
                rows.append({
                    'query_id': qid, 'repeat': repeat + 1, 'max_length': max_length,
                    'batch_size': batch_size, 'num_docs': len(texts),
                    'time_ms': round(total_ms, 3),
                    'tokenization_ms': round(tokenizer_ms, 3),
                    'inference_ms': round(inference_ms, 3),
                    'ndcg_at_10': ndcg_at_10(ordered, qrels[qid]),
                    'recall_at_10': recall_at_10(ordered, qrels[qid]),
                    'top10_ids': json.dumps(ordered[:TOP_K]),
                })
                if i % 10 == 0 or i == len(sampled):
                    print(f'  {i}/{len(sampled)} claims', flush=True)

    save_csv(out / 'per_query.csv', rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['max_length'], row['batch_size'])].append(row)
    summary = []
    for (max_length, batch_size), subset in sorted(grouped.items()):
        # Avoid treating repeated inferences as independent quality observations.
        first_pass = [r for r in subset if r['repeat'] == 1]
        times = [r['time_ms'] for r in subset]
        summary.append({
            'max_length': max_length, 'batch_size': batch_size,
            'queries': len(first_pass), 'repeats': args.repeats,
            'rerank_p50_ms': round(statistics.median(times), 2),
            'rerank_p95_ms': round(pct(times, 95), 2),
            'tokenization_p50_ms': round(statistics.median(r['tokenization_ms'] for r in subset), 2),
            'inference_p50_ms': round(statistics.median(r['inference_ms'] for r in subset), 2),
            'ndcg_at_10_sample': round(statistics.mean(r['ndcg_at_10'] for r in first_pass), 5),
            'recall_at_10_sample': round(statistics.mean(r['recall_at_10'] for r in first_pass), 5),
        })
    save_csv(out / 'summary.csv', summary)
    print('\nMEDCPT SPEED RESULTS (direct one-call budget, same candidates)')
    for s in summary:
        print(f"length={s['max_length']} batch={s['batch_size']}  p50={s['rerank_p50_ms']:.0f} ms "
              f"p95={s['rerank_p95_ms']:.0f} ms  "
              f"sample nDCG@10={s['ndcg_at_10_sample']:.4f}")
    print(f'Saved to: {out}', flush=True)


if __name__ == '__main__':
    main()
