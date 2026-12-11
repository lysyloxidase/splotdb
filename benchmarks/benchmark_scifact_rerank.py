"""SciFact retrieval + biomedical MedCPT cross-encoder reranking for SplotDB.

Run from splotdb_project root:
    python benchmarks/benchmark_scifact_rerank.py --limit-queries 10
    python benchmarks/benchmark_scifact_rerank.py

The code is read-only with respect to SplotDB. This is an EXPLORATORY test,
not independent final validation: the SciFact test split has already been
consulted while selecting the candidate-pool size.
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

DATA = Path("data/scifact")
RUNS = Path("runs")
COLLECTION_NAME = "scifact"
RETRIEVER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "ncbi/MedCPT-Cross-Encoder"
TOP_K = 10
RRF_K = 60


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_queries_and_qrels():
    queries = {str(x["_id"]): x["text"] for x in read_jsonl(DATA / "queries.jsonl")}
    labels = defaultdict(dict)
    with (DATA / "qrels" / "test.tsv").open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            labels[str(r["query-id"])][str(r["corpus-id"])] = int(r["score"])
    ids = sorted(set(queries) & set(labels), key=lambda q: (not q.isdigit(), int(q) if q.isdigit() else q))
    if len(ids) != 300:
        raise RuntimeError(f"SciFact test powinien mieć 300 twierdzeń; mam {len(ids)}.")
    return queries, labels, ids


def find_db():
    candidates = []
    for p in RUNS.glob("**/splot.db"):
        try:
            # Inspect databases read-only without modifying their state.
            uri = p.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as conn:
                for coll, count in conn.execute(
                    "SELECT collection, COUNT(*) FROM documents GROUP BY collection"
                ):
                    if int(count) == 5183 and coll.lower() == COLLECTION_NAME:
                        candidates.append((p.stat().st_mtime, p, coll))
        except (sqlite3.Error, OSError):
            continue
    if not candidates:
        raise FileNotFoundError("Nie znalazłem bazy SciFact z 5183 dokumentami w runs/**/splot.db")
    _, p, coll = max(candidates, key=lambda item: item[0])
    return p, coll


def rrf_ranking(vector_ids, lexical_ids):
    """Predeclared 50/50 RRF; does not consult any evaluation labels."""
    scores = defaultdict(float)
    for ids in (vector_ids, lexical_ids):
        for position, doc_id in enumerate(ids, start=1):
            scores[doc_id] += 0.5 / (RRF_K + position)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))


def compute_metrics(ranked, qrels):
    gold = {id_ for id_, grade in qrels.items() if grade > 0}
    recall = len(set(ranked[:TOP_K]) & gold) / len(gold) if gold else 0.0
    dcg = sum(
        (2 ** qrels.get(id_, 0) - 1) / math.log2(i + 2)
        for i, id_ in enumerate(ranked[:TOP_K])
    )
    ideal = sorted((grade for grade in qrels.values() if grade > 0), reverse=True)[:TOP_K]
    idcg = sum((2 ** grade - 1) / math.log2(i + 2) for i, grade in enumerate(ideal))
    return recall, dcg / idcg if idcg else 0.0


def percentile(numbers, p):
    if not numbers:
        return float("nan")
    s = sorted(numbers)
    return s[min(len(s) - 1, math.ceil(len(s) * p) - 1)]


def paired_bootstrap(a, b, repeats=2000, seed=42):
    assert len(a) == len(b) and a
    diffs = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(repeats))
    return statistics.fmean(diffs), means[int(repeats * 0.025)], means[int(repeats * 0.975)]


def normalize_abstract(text):
    # In existing SciFact index the first line is the title, followed by abstract.
    # Leave intact; tokenizer performs a fixed-length truncation for reproducibility.
    return text.strip()


def medcpt_scores(model, tokenizer, torch, device, query, documents, batch_size, max_length):
    """Return *relevance logits*, not probabilities and not evidence labels."""
    scores = []
    for start in range(0, len(documents), batch_size):
        docs = documents[start:start + batch_size]
        batch = tokenizer(
            [query] * len(docs), docs,
            truncation=True, padding=True, max_length=max_length,
            return_tensors="pt",
        )
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.inference_mode():
            logits = model(**batch).logits.reshape(-1)
        scores.extend(float(x) for x in logits.detach().cpu().tolist())
    return scores


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    ap = argparse.ArgumentParser(description="SciFact MedCPT reranking (read-only SplotDB).")
    ap.add_argument("--limit-queries", type=int, default=300, help="np. 10 na próbę (pełny: 300)")
    ap.add_argument("--pool", type=int, default=50, help="liczba HNSW i BM25 kandydatów, default 50")
    ap.add_argument("--ef-search", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    ap.add_argument("--out-dir", default="", help="opcjonalnie: katalog na wyniki, wznowienie po przerwaniu")
    args = ap.parse_args()
    if not (1 <= args.limit_queries <= 300):
        ap.error("--limit-queries musi być w zakresie 1..300")
    if not (10 <= args.pool <= 100):
        ap.error("--pool musi być w zakresie 10..100")
    if args.batch_size <= 0 or args.max_length < 32 or args.ef_search < 1:
        ap.error("Niepoprawne parametry batch-size, max-length lub ef-search")
    return args


def main():
    args = parse_args()
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from splotdb import SplotDB
    import torch

    torch.manual_seed(42)
    queries, qrels, query_ids = load_queries_and_qrels()
    query_ids = query_ids[:args.limit_queries]
    db_path, collection = find_db()

    if args.device == "auto":
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        dev = args.device
    if dev == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Urządzenie MPS nie jest dostępne; uruchom z --device cpu")
    device = torch.device(dev)

    if args.out_dir:
        output = Path(args.out_dir)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output = RUNS / f"scifact_rerank_{stamp}_{args.limit_queries}q"
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "per_query.jsonl"
    config = {
        "dataset": "BEIR/SciFact/test", "database": str(db_path.resolve()),
        "collection": collection, "retriever_model": RETRIEVER_MODEL,
        "reranker": RERANK_MODEL, "pool_per_branch": args.pool,
        "rrf_k": RRF_K, "rrf_weights": [0.5, 0.5],
        "ef_search": args.ef_search, "max_length": args.max_length,
        "device": dev, "batch_size": args.batch_size,
        "query_ids": query_ids,
        "important": "Exploratory: SciFact test qrels previously inspected. Model outputs are retrieval relevance logits, not support/refute judgments.",
    }
    config_path = output / "experiment.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous != config:
            raise ValueError("Parametry są inne niż w poprzednim uruchomieniu. Użyj nowego katalogu wyników.")
    else:
        config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    done = {}
    if cache.exists():
        for x in read_jsonl(cache):
            if x["query_id"] in done:
                raise RuntimeError("Duplikaty query_id w cache; sprawdź per_query.jsonl")
            done[x["query_id"]] = x
    remaining_ids = [qid for qid in query_ids if qid not in done]
    print(f"SciFact DB: {db_path}; claims: {len(query_ids)}; to process: {len(remaining_ids)}", flush=True)
    print(f"Model: {RERANK_MODEL}; device: {dev}; pool={args.pool}; output: {output}", flush=True)

    if remaining_ids:
        print("Loading query embeddings model...", flush=True)
        embedder = SentenceTransformer(RETRIEVER_MODEL)
        query_vectors = embedder.encode(
            [queries[qid] for qid in remaining_ids], batch_size=32,
            normalize_embeddings=True, show_progress_bar=True
        )
        print("Loading biomedical reranker (first run downloads model)...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(RERANK_MODEL)
        model = AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL)
        if getattr(model.config, "num_labels", 1) != 1:
            raise RuntimeError("Expected single-score cross-encoder, got multiple labels")
        model.to(device).eval()

        with SplotDB(str(db_path)) as db:
            status = db.hnsw_status(collection)
            if not status["fresh"]:
                raise RuntimeError("HNSW index is stale; do not rebuild in this benchmark")
            # Warm caches, then time candidate retrieval separately from model inference.
            db.search_approx(collection, query_vectors[0].tolist(), limit=args.pool,
                             ef_search=args.ef_search)
            db.search_keyword(collection, queries[remaining_ids[0]], limit=args.pool)
            with cache.open("a", encoding="utf-8") as append:
                for i, (qid, vec) in enumerate(zip(remaining_ids, query_vectors), 1):
                    t0 = time.perf_counter()
                    vs = db.search_approx(collection, vec.tolist(), limit=args.pool,
                                          ef_search=args.ef_search)
                    bs = db.search_keyword(collection, queries[qid], limit=args.pool)
                    retrieval_ms = (time.perf_counter() - t0) * 1000
                    vs_ids, bs_ids = [r["id"] for r in vs], [r["id"] for r in bs]
                    fused = rrf_ranking(vs_ids, bs_ids)
                    documents = {r["id"]: normalize_abstract(r["text"]) for r in vs + bs}
                    candidates = fused  # same union, RRF order; no labels leak to reranker
                    t1 = time.perf_counter()
                    logits = medcpt_scores(
                        model, tokenizer, torch, device, queries[qid],
                        [documents[id_] for id_ in candidates],
                        args.batch_size, args.max_length,
                    )
                    inference_ms = (time.perf_counter() - t1) * 1000
                    ranked = sorted(zip(candidates, logits), key=lambda t: (-t[1], t[0]))
                    ranked_ids = [id_ for id_, _ in ranked]
                    rrf_recall, rrf_ndcg = compute_metrics(fused, qrels[qid])
                    med_recall, med_ndcg = compute_metrics(ranked_ids, qrels[qid])
                    gold_ids = {id_ for id_, grade in qrels[qid].items() if grade > 0}
                    row = {
                        "query_id": qid, "query_text": queries[qid],
                        "candidate_count": len(candidates),
                        "candidate_has_gold": int(bool(gold_ids & set(candidates))),
                        "rrf_recall_at_10": rrf_recall, "rrf_ndcg_at_10": rrf_ndcg,
                        "rerank_recall_at_10": med_recall, "rerank_ndcg_at_10": med_ndcg,
                        "rrf_has_gold_at_10": int(bool(gold_ids & set(fused[:TOP_K]))),
                        "rerank_has_gold_at_10": int(bool(gold_ids & set(ranked_ids[:TOP_K]))),
                        "retrieval_ms": retrieval_ms,
                        "reranking_ms": inference_ms,
                        "rrf_top10": fused[:TOP_K], "rerank_top10": ranked_ids[:TOP_K],
                        "gold_ids": sorted(gold_ids),
                    }
                    append.write(json.dumps(row, ensure_ascii=False) + "\n")
                    append.flush()  # checkpoint after each claim
                    done[qid] = row
                    if i % 5 == 0 or i == len(remaining_ids):
                        print(f"Processed {len(done)}/{len(query_ids)} claims; last rerank {inference_ms:.0f} ms", flush=True)

    records = [done[qid] for qid in query_ids]
    ndcg_rrf = [r["rrf_ndcg_at_10"] for r in records]
    ndcg_rerank = [r["rerank_ndcg_at_10"] for r in records]
    delta, low, high = paired_bootstrap(ndcg_rerank, ndcg_rrf)
    summary = {
        "queries": len(records),
        "candidate_claims_with_gold": sum(r["candidate_has_gold"] for r in records),
        "rrf_recall_at_10": statistics.fmean(r["rrf_recall_at_10"] for r in records),
        "rrf_ndcg_at_10": statistics.fmean(ndcg_rrf),
        "rerank_recall_at_10": statistics.fmean(r["rerank_recall_at_10"] for r in records),
        "rerank_ndcg_at_10": statistics.fmean(ndcg_rerank),
        "rrf_missed_claims": sum(not r["rrf_has_gold_at_10"] for r in records),
        "rerank_missed_claims": sum(not r["rerank_has_gold_at_10"] for r in records),
        "rerank_recovers_rrf_miss": sum(not r["rrf_has_gold_at_10"] and r["rerank_has_gold_at_10"] for r in records),
        "rerank_loses_rrf_hit": sum(r["rrf_has_gold_at_10"] and not r["rerank_has_gold_at_10"] for r in records),
        "delta_ndcg_at_10": delta,
        "ci95_low": low, "ci95_high": high,
        "retrieval_p50_ms": statistics.median(r["retrieval_ms"] for r in records),
        "retrieval_p95_ms": percentile([r["retrieval_ms"] for r in records], .95),
        "rerank_p50_ms": statistics.median(r["reranking_ms"] for r in records),
        "rerank_p95_ms": percentile([r["reranking_ms"] for r in records], .95),
    }
    flat = [{k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v
             for k, v in row.items()} for row in records]
    save_csv(output / "per_query.csv", flat)
    save_csv(output / "summary.csv", [summary])
    print("\nSciFact RERANK RESULTS", flush=True)
    print(f"RRF: Recall@10={summary['rrf_recall_at_10']:.4f}, nDCG@10={summary['rrf_ndcg_at_10']:.4f}, missed={summary['rrf_missed_claims']}", flush=True)
    print(f"MedCPT: Recall@10={summary['rerank_recall_at_10']:.4f}, nDCG@10={summary['rerank_ndcg_at_10']:.4f}, missed={summary['rerank_missed_claims']}", flush=True)
    print(f"MedCPT - RRF delta nDCG@10={delta:+.4f}, exploratory bootstrap CI95 [{low:+.4f}, {high:+.4f}]", flush=True)
    print(f"Recovered={summary['rerank_recovers_rrf_miss']}; lost={summary['rerank_loses_rrf_hit']}", flush=True)
    print(f"p50 retrieval={summary['retrieval_p50_ms']:.1f} ms; p50 reranking={summary['rerank_p50_ms']:.1f} ms", flush=True)
    print(f"Saved to: {output}", flush=True)


if __name__ == "__main__":
    main()
