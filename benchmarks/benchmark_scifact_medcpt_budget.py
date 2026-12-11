"""SciFact: evaluate MedCPT reranking budget 10/20/40 (read-only SplotDB).

Existing benchmark from this project is reused, with the same RRF(50/50),
embedding model, Cross-Encoder and SciFact test labels. No gold-label information
is used for retrieval, selection or ordering.

Run from splotdb_project root:
  python benchmarks/benchmark_scifact_medcpt_budget.py --limit-queries 10
  python benchmarks/benchmark_scifact_medcpt_budget.py

Warning: SciFact/test was examined during model selection; results are
EXPLORATORY and require independent validation before scientific claims.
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
COLLECTION = "scifact"
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "ncbi/MedCPT-Cross-Encoder"
RRF_K = 60
K = 10


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_test():
    qs = {str(x["_id"]): x["text"] for x in read_jsonl(DATA / "queries.jsonl")}
    qrels = defaultdict(dict)
    with (DATA / "qrels" / "test.tsv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            qrels[str(r["query-id"])][str(r["corpus-id"])] = int(r["score"])
    ids = sorted(set(qs).intersection(qrels), key=lambda v: (not v.isdigit(), int(v) if v.isdigit() else v))
    if len(ids) != 300:
        raise RuntimeError(f"SciFact/test should have 300 claims; found {len(ids)}")
    return qs, qrels, ids


def find_scifact_db():
    matches = []
    for p in RUNS.glob("**/splot.db"):
        try:
            uri = p.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as c:
                count = c.execute(
                    "SELECT COUNT(*) FROM documents WHERE collection=?", (COLLECTION,)
                ).fetchone()[0]
                if count == 5183:
                    matches.append((p.stat().st_mtime, p))
        except (sqlite3.Error, OSError):
            continue
    if not matches:
        raise FileNotFoundError("No SciFact SplotDB with 5183 articles under runs/**/splot.db")
    return max(matches)[1]


def rrf(vector_ids, bm25_ids):
    scores = defaultdict(float)
    for ranking in (vector_ids, bm25_ids):
        for i, doc_id in enumerate(ranking, 1):
            scores[doc_id] += 0.5 / (RRF_K + i)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))


def evaluate(ranked, labels):
    relevant = {doc_id for doc_id, rel in labels.items() if rel > 0}
    recall = len(relevant.intersection(ranked[:K])) / len(relevant) if relevant else 0.0
    dcg = sum((2 ** labels.get(doc, 0) - 1) / math.log2(i + 2)
              for i, doc in enumerate(ranked[:K]))
    ideal = sorted((rel for rel in labels.values() if rel > 0), reverse=True)[:K]
    denom = sum((2 ** rel - 1) / math.log2(i + 2) for i, rel in enumerate(ideal))
    return recall, dcg / denom if denom else 0.0


def rank_scored_prefix(candidates, scores, budget):
    """Rank only top 'budget' RRF candidates; ties sorted by document ID."""
    assert budget >= K
    n = min(budget, len(candidates), len(scores))
    return [doc_id for doc_id, _ in sorted(
        zip(candidates[:n], scores[:n]), key=lambda x: (-x[1], x[0])
    )]


def percentile(values, fraction):
    values = sorted(values)
    return values[min(len(values) - 1, math.ceil(len(values) * fraction) - 1)]


def paired_bootstrap(left, right, repeats=2000, seed=42):
    diffs = [a - b for a, b in zip(left, right)]
    rng = random.Random(seed)
    sampled = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs)))
                     for _ in range(repeats))
    return statistics.fmean(diffs), sampled[int(.025 * repeats)], sampled[int(.975 * repeats)]


def dump_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit-queries", type=int, default=300)
    p.add_argument("--pool", type=int, default=50, help="Top N from each retriever, default=50")
    p.add_argument("--budgets", default="10,20,40", help="RRF prefixes scored by MedCPT")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--ef-search", type=int, default=128)
    p.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    p.add_argument("--out-dir", default="")
    args = p.parse_args()
    try:
        budgets = [int(x.strip()) for x in args.budgets.split(",")]
    except ValueError:
        p.error("--budgets must be comma-separated integers such as 10,20,40")
    if not budgets or len(budgets) != len(set(budgets)) or budgets != sorted(budgets):
        p.error("Budgets must be unique and increasing")
    if any(x < 10 or x > 100 for x in budgets):
        p.error("Budgets must be in [10,100]")
    if not 1 <= args.limit_queries <= 300 or not 10 <= args.pool <= 100:
        p.error("Invalid number of queries or candidate pool")
    if args.batch_size <= 0 or args.max_length < 32 or args.ef_search <= 0:
        p.error("Invalid batch size, max length or ef_search")
    args.budgets = budgets
    return args


def synchronize(torch, device):
    # The model is run on MPS asynchronously; synchronize for meaningful timings.
    if device.type == "mps":
        torch.mps.synchronize()


def score_group(model, tokenizer, torch, device, query, texts, batch_size, max_length):
    """Returns relevance logits for one group; no classifier labels/probabilities."""
    values = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        features = tokenizer(
            [query] * len(chunk), chunk,
            truncation=True, padding=True, max_length=max_length,
            return_tensors="pt",
        )
        features = {k: v.to(device) for k, v in features.items()}
        with torch.inference_mode():
            out = model(**features).logits.reshape(-1)
        values.extend(float(x) for x in out.detach().cpu().tolist())
    return values


def main():
    args = parse_args()
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from splotdb import SplotDB
    import torch

    queries, qrels, ids = load_test()
    ids = ids[:args.limit_queries]
    db_path = find_scifact_db()
    device_name = ("mps" if torch.backends.mps.is_available() else "cpu") if args.device == "auto" else args.device
    if device_name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable. Use --device cpu")
    device = torch.device(device_name)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = Path(args.out_dir) if args.out_dir else RUNS / f"scifact_medcpt_budget_{stamp}_{len(ids)}q"
    out.mkdir(parents=True, exist_ok=True)

    config = {
        "dataset": "BEIR/SciFact/test", "ids": ids, "db_path": str(db_path.resolve()),
        "embedding_model": EMBEDDER, "rerank_model": RERANKER,
        "pool_per_branch": args.pool, "budgets": args.budgets,
        "max_length": args.max_length, "batch_size": args.batch_size,
        "ef_search": args.ef_search, "device": device_name,
        "rrf_k": RRF_K, "rrf_weights": [0.5, 0.5],
        "note": "Exploratory, labels never used in candidate selection. "
                "Budget latency is cumulative inference of incrementally scored groups; "
                "confirm selected budget with a separate one-budget benchmark."
    }
    cp = out / "experiment.json"
    if cp.exists():
        if json.loads(cp.read_text(encoding="utf-8")) != config:
            raise RuntimeError("Existing output directory has different parameters. Use new --out-dir.")
    else:
        cp.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    cache = out / "per_query.jsonl"
    done = {}
    if cache.exists():
        for r in read_jsonl(cache):
            if r["query_id"] in done:
                raise RuntimeError("Duplicate query_id in cache")
            done[r["query_id"]] = r
    remaining = [q for q in ids if q not in done]
    print(f"SciFact SplotDB: {db_path}; queries={len(ids)}; remaining={len(remaining)}", flush=True)
    print(f"MedCPT: device={device_name}; pool={args.pool}; budgets={args.budgets}", flush=True)

    if remaining:
        embedder = SentenceTransformer(EMBEDDER)
        vectors = embedder.encode([queries[q] for q in remaining], batch_size=32,
                                  normalize_embeddings=True, show_progress_bar=True)
        tokenizer = AutoTokenizer.from_pretrained(RERANKER)
        model = AutoModelForSequenceClassification.from_pretrained(RERANKER).to(device).eval()
        if getattr(model.config, "num_labels", None) != 1:
            raise RuntimeError("Expected 1-dimensional cross-encoder relevance logits")
        torch.manual_seed(42)
        with SplotDB(str(db_path)) as db:
            if not db.hnsw_status(COLLECTION)["fresh"]:
                raise RuntimeError("HNSW stale; existing database was not modified")
            db.search_approx(COLLECTION, vectors[0].tolist(), limit=args.pool,
                             ef_search=args.ef_search)
            db.search_keyword(COLLECTION, queries[remaining[0]], limit=args.pool)
            with cache.open("a", encoding="utf-8") as f:
                for qid, vec in zip(remaining, vectors):
                    retrieval_start = time.perf_counter()
                    v = db.search_approx(COLLECTION, vec.tolist(), limit=args.pool,
                                         ef_search=args.ef_search)
                    b = db.search_keyword(COLLECTION, queries[qid], limit=args.pool)
                    retrieval_ms = (time.perf_counter() - retrieval_start) * 1000
                    candidates = rrf([x["id"] for x in v], [x["id"] for x in b])
                    documents = {x["id"]: x["text"].strip() for x in v + b}
                    gold = {d for d, grade in qrels[qid].items() if grade > 0}
                    row = {
                        "query_id": qid, "query_text": queries[qid],
                        "candidate_count": len(candidates),
                        "candidate_has_gold": int(bool(set(candidates) & gold)),
                        "retrieval_ms": retrieval_ms,
                        "rrf_recall_at_10": evaluate(candidates, qrels[qid])[0],
                        "rrf_ndcg_at_10": evaluate(candidates, qrels[qid])[1],
                        "rrf_has_gold_at_10": int(bool(set(candidates[:10]) & gold)),
                        "rrf_top10": candidates[:10], "gold_ids": sorted(gold),
                    }
                    scores = []
                    cumulative_ms = 0.0
                    previous_boundary = 0
                    for budget in args.budgets:
                        boundary = min(budget, len(candidates))
                        if boundary > previous_boundary:
                            subset = [documents[d] for d in candidates[previous_boundary:boundary]]
                            synchronize(torch, device)
                            tic = time.perf_counter()
                            partial = score_group(model, tokenizer, torch, device,
                                                  queries[qid], subset, args.batch_size,
                                                  args.max_length)
                            synchronize(torch, device)
                            cumulative_ms += (time.perf_counter() - tic) * 1000
                            scores.extend(partial)
                            previous_boundary = boundary
                        reranked = rank_scored_prefix(candidates, scores, budget)
                        rec, ndcg = evaluate(reranked, qrels[qid])
                        row[f"med_{budget}"] = {
                            "recall_at_10": rec, "ndcg_at_10": ndcg,
                            "has_gold_at_10": int(bool(set(reranked[:10]) & gold)),
                            "rerank_ms_cumulative": cumulative_ms,
                            "ranked_top10": reranked[:10],
                        }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    done[qid] = row
                    if len(done) % 10 == 0 or len(done) == len(ids):
                        print(f"Processed {len(done)}/{len(ids)}; last {args.budgets[-1]}-budget "
                              f"{cumulative_ms:.0f} ms", flush=True)

    rows = [done[qid] for qid in ids]
    rrf_ndcg = [r["rrf_ndcg_at_10"] for r in rows]
    summary = [{
        "method": "RRF", "budget": 0, "queries": len(rows),
        "recall_at_10": statistics.fmean(r["rrf_recall_at_10"] for r in rows),
        "ndcg_at_10": statistics.fmean(rrf_ndcg),
        "missed_claims": sum(not r["rrf_has_gold_at_10"] for r in rows),
        "retrieval_p50_ms": statistics.median(r["retrieval_ms"] for r in rows),
        "rerank_p50_ms": 0.0, "rerank_p95_ms": 0.0,
        "delta_ndcg_vs_rrf": 0.0, "ci95_low": 0.0, "ci95_high": 0.0,
    }]
    for budget in args.budgets:
        n = [r[f"med_{budget}"]["ndcg_at_10"] for r in rows]
        lat = [r[f"med_{budget}"]["rerank_ms_cumulative"] for r in rows]
        d, lo, hi = paired_bootstrap(n, rrf_ndcg)
        summary.append({
            "method": "MedCPT", "budget": budget, "queries": len(rows),
            "recall_at_10": statistics.fmean(r[f"med_{budget}"]["recall_at_10"] for r in rows),
            "ndcg_at_10": statistics.fmean(n),
            "missed_claims": sum(not r[f"med_{budget}"]["has_gold_at_10"] for r in rows),
            "retrieval_p50_ms": statistics.median(r["retrieval_ms"] for r in rows),
            "rerank_p50_ms": statistics.median(lat),
            "rerank_p95_ms": percentile(lat, .95),
            "delta_ndcg_vs_rrf": d, "ci95_low": lo, "ci95_high": hi,
        })

    dump_csv(out / "summary.csv", summary)
    flat = []
    for r in rows:
        a = {k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v
             for k, v in r.items() if not k.startswith("med_")}
        for budget in args.budgets:
            for k, v in r[f"med_{budget}"].items():
                a[f"med_{budget}_{k}"] = json.dumps(v) if isinstance(v, list) else v
        flat.append(a)
    dump_csv(out / "per_query.csv", flat)
    print("\nRESULTS (same retriever, same model; only #scored candidates differs)")
    for r in summary:
        print(f"{r['method']} budget={r['budget']}: Recall@10={r['recall_at_10']:.4f}, "
              f"nDCG@10={r['ndcg_at_10']:.4f}, missed={r['missed_claims']}, "
              f"rerank p50={r['rerank_p50_ms']:.1f} ms", flush=True)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
