"""SplotDB SciFact: candidate pool ablation (10, 25, 50, 100).

Run in splotdb_project:
    python benchmarks/benchmark_scifact_candidate_pools.py

This experiment reads the existing SciFact DB and BEIR test labels, never reindexes,
never changes SplotDB source code, and does not train/tune models. It compares
candidate coverage and fixed 50/50 reciprocal rank fusion. Results are
exploratory; use a separate validation dataset for configuration decisions.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import sqlite3
from contextlib import closing
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from sentence_transformers import SentenceTransformer
from splotdb import SplotDB, embedding_space_id

DATA = Path('data/scifact')
RUNS = Path('runs')
POOLS = (10, 25, 50, 100)
MAX_POOL = max(POOLS)
TOP_K = 10
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
EF_SEARCH = 128
RRF_CONSTANT = 60


def read_jsonl(path):
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def find_scifact_db():
    """Identify collection by corpus size, rather than selecting latest NFCorpus DB."""
    matches = []
    for path in RUNS.glob('**/splot.db'):
        try:
            uri = path.resolve().as_uri() + '?mode=ro'
            with closing(sqlite3.connect(uri, uri=True, timeout=2)) as conn:
                for name, count in conn.execute(
                    'SELECT collection, COUNT(*) FROM documents GROUP BY collection'
                ):
                    if count == 5183 and 'scifact' in name.lower():
                        matches.append((path.stat().st_mtime, path, name))
        except (sqlite3.Error, OSError):
            continue
    if not matches:
        raise FileNotFoundError(
            'Nie znaleziono bazy SciFact (5183 dokumenty) w runs/**/splot.db. '
            'Sprawdź wynik: find runs -name splot.db'
        )
    _, db_path, collection = max(matches)
    return db_path, collection


def load_data():
    queries = {r['_id']: r['text'] for r in read_jsonl(DATA / 'queries.jsonl')}
    gold = defaultdict(dict)
    with (DATA / 'qrels' / 'test.tsv').open(encoding='utf-8', newline='') as fh:
        for row in csv.DictReader(fh, delimiter='\t'):
            gold[row['query-id']][row['corpus-id']] = int(row['score'])
    qids = sorted(set(queries) & set(gold), key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x))
    if len(qids) != 300:
        raise ValueError(f'Expected 300 SciFact test claims, got {len(qids)}')
    return queries, gold, qids


def fuse_rrf(v_ids, b_ids, k=TOP_K):
    """Equal weights, independent candidate lists, deterministic ID tie-break."""
    scores = defaultdict(float)
    for ids in (v_ids, b_ids):
        for rank, item_id in enumerate(ids, 1):
            scores[item_id] += 0.5 / (RRF_CONSTANT + rank)
    return [key for key, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]]


def metrics(ids, relevance):
    relevant = {id_ for id_, score in relevance.items() if score > 0}
    recall = len(relevant.intersection(ids[:TOP_K])) / len(relevant) if relevant else 0.0
    dcg = sum((2 ** relevance.get(id_, 0) - 1) / math.log2(pos + 2)
              for pos, id_ in enumerate(ids[:TOP_K]))
    ideal = sorted((score for score in relevance.values() if score > 0), reverse=True)[:TOP_K]
    idcg = sum((2**score - 1) / math.log2(pos + 2) for pos, score in enumerate(ideal))
    return recall, dcg / idcg if idcg else 0.0


def baseline_misses():
    """Previously saved baseline from SciFact; optional for measuring recovered failures."""
    paths = sorted(RUNS.glob('scifact_eval_*/per_query.csv'),
                   key=lambda x: x.stat().st_mtime, reverse=True)
    for path in paths:
        with path.open(encoding='utf-8', newline='') as fh:
            rows = list(csv.DictReader(fh))
        selected = [r for r in rows if r.get('method') == 'HYBRID_50_50']
        if len(selected) == 300:
            missed = {r['query_id'] for r in selected if float(r['recall_at_10']) == 0}
            return missed, path
    return None, None


def save_csv(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    queries, gold, qids = load_data()
    db_path, collection = find_scifact_db()
    missing_old, baseline_path = baseline_misses()
    print(f'DB: {db_path} | collection: {collection}', flush=True)
    print(f'Queries: {len(qids)} | model: {MODEL}', flush=True)
    print(f'Previous baseline: {baseline_path if baseline_path else "not found (optional)"}', flush=True)
    model = SentenceTransformer(MODEL)
    vectors = model.encode([queries[q] for q in qids], normalize_embeddings=True,
                           batch_size=32, show_progress_bar=True)
    output = RUNS / ('scifact_pools_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    latencies = []
    with SplotDB(str(db_path)) as db:
        if not db.hnsw_status(collection)['fresh']:
            raise RuntimeError('Indeks HNSW nieaktualny; zatrzymuję test.')
        space = embedding_space_id(MODEL, db.dimensions(collection))
        # Load/cold-warm indexes before collecting timings.
        _ = db.search_approx(collection, vectors[0].tolist(), limit=MAX_POOL, ef_search=EF_SEARCH, embedding_space=space)
        _ = db.search_keyword(collection, queries[qids[0]], limit=MAX_POOL)
        for i, (qid, vec) in enumerate(zip(qids, vectors), 1):
            t0 = time.perf_counter()
            vhits = db.search_approx(collection, vec.tolist(), limit=MAX_POOL, ef_search=EF_SEARCH, embedding_space=space)
            t1 = time.perf_counter()
            bhits = db.search_keyword(collection, queries[qid], limit=MAX_POOL)
            t2 = time.perf_counter()
            v_ids = [x['id'] for x in vhits]
            b_ids = [x['id'] for x in bhits]
            latencies.append({'hnsw_ms': (t1 - t0) * 1000, 'bm25_ms': (t2 - t1) * 1000})
            relevant = {item for item, grade in gold[qid].items() if grade > 0}
            for pool in POOLS:
                va, ba = v_ids[:pool], b_ids[:pool]
                union = set(va) | set(ba)
                rank = fuse_rrf(va, ba)
                recall, ndcg = metrics(rank, gold[qid])
                rows.append({
                    'query_id': qid, 'query_text': queries[qid], 'pool_per_branch': pool,
                    'vector_recall_candidates': len(set(va) & relevant) / len(relevant),
                    'bm25_recall_candidates': len(set(ba) & relevant) / len(relevant),
                    'union_recall_candidates': len(union & relevant) / len(relevant),
                    'union_has_gold': int(bool(union & relevant)),
                    'rrf_recall_at_10': recall, 'rrf_ndcg_at_10': ndcg,
                    'rrf_has_gold_at_10': int(bool(set(rank) & relevant)),
                    'rrf_top10': json.dumps(rank, ensure_ascii=False),
                    'gold_ids': json.dumps(sorted(relevant)),
                })
            if i % 25 == 0 or i == len(qids):
                print(f'Processed {i}/{len(qids)} claims', flush=True)

    summary = []
    for pool in POOLS:
        subset = [r for r in rows if r['pool_per_branch'] == pool]
        selected = {r['query_id']: r for r in subset}
        stats = {
            'pool_per_branch': pool,
            'union_candidate_recall': statistics.fmean(r['union_recall_candidates'] for r in subset),
            'union_claims_with_gold': sum(r['union_has_gold'] for r in subset),
            'rrf_recall_at_10': statistics.fmean(r['rrf_recall_at_10'] for r in subset),
            'rrf_ndcg_at_10': statistics.fmean(r['rrf_ndcg_at_10'] for r in subset),
            'rrf_claims_without_gold_top10': sum(not r['rrf_has_gold_at_10'] for r in subset),
        }
        if missing_old is not None:
            stats['previous_50_50_missed'] = len(missing_old)
            stats['previously_missed_now_recovered'] = sum(
                selected[q]['rrf_has_gold_at_10'] for q in missing_old if q in selected
            )
        summary.append(stats)
    save_csv(output / 'summary.csv', summary)
    save_csv(output / 'per_query.csv', rows)
    (output / 'experiment.json').write_text(json.dumps({
        'dataset': 'BEIR SciFact test', 'model': MODEL, 'db_path': str(db_path),
        'collection': collection, 'pools_per_branch': POOLS, 'ef_search': EF_SEARCH,
        'rrf_constant': RRF_CONSTANT, 'vector_weight': 0.5, 'graph_enabled': False,
        'note': 'All pool sizes are truncated from the SAME top-100 ranking on each branch. '
                'Latency is measured for candidate retrieval at max pool=100, not for each truncation. '
                'This is an exploratory study, not independent final validation.',
    }, ensure_ascii=False, indent=2), encoding='utf8')
    print('\nRESULTS:')
    for row in summary:
        print('Pool={pool_per_branch}: candidate_recall={union_candidate_recall:.4f}; '
              'covered_claims={union_claims_with_gold}/300; '
              'RRF Recall@10={rrf_recall_at_10:.4f}; RRF nDCG@10={rrf_ndcg_at_10:.4f}; '
              'RRF missing Top10={rrf_claims_without_gold_top10}'.format(**row))
        if 'previously_missed_now_recovered' in row:
            print('  Recovered vs previous baseline:', row['previously_missed_now_recovered'],
                  '/', row['previous_50_50_missed'])
    print('Candidate retrieval p50: HNSW={:.2f} ms; BM25={:.2f} ms'.format(
        statistics.median(x['hnsw_ms'] for x in latencies),
        statistics.median(x['bm25_ms'] for x in latencies)))
    print('Saved to:', output)


if __name__ == '__main__':
    main()
