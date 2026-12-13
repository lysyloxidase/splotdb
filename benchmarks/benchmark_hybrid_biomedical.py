"""Compare SplotDB HNSW, BM25 and predefined hybrid variants on NFCorpus.

Uses a previously indexed NFCorpus SplotDB database; does not rebuild it.
Uses the same precomputed query embeddings for all vector-based methods.
The evidence graph is deliberately disabled in this ablation. This script
reports all predefined variants; it does not select the best on the test set.

Run from the splotdb_project directory:
    python benchmarks/benchmark_hybrid_biomedical.py
"""

from __future__ import annotations

import csv
import json
import math
import random
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from sentence_transformers import SentenceTransformer
from splotdb import SplotDB, embedding_space_id


DATASET = Path("data/nfcorpus")
RUNS = Path("runs")
COLLECTION = "nfcorpus"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
K = 10
EF_SEARCH = 128
VECTOR_WEIGHT = 0.7  # Fixed beforehand. Do not tune on the test set.
BALANCED_VECTOR_WEIGHT = 0.5  # Symmetric RRF, not tuned on test relevance.
MIN_KEYWORD_RESULTS = 1  # Preserve the best lexical candidate in top K.
BOOTSTRAP_SAMPLES = 2000


def load_queries_and_labels():
    with (DATASET / "queries.jsonl").open(encoding="utf-8") as handle:
        queries = {
            item["_id"]: item["text"]
            for item in (json.loads(line) for line in handle)
        }

    qrels = defaultdict(dict)
    with (DATASET / "qrels" / "test.tsv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            qrels[row["query-id"]][row["corpus-id"]] = int(row["score"])

    query_ids = sorted(qid for qid in qrels if qid in queries)
    if not query_ids:
        raise RuntimeError("No matching test queries and relevance labels were found")
    return queries, qrels, query_ids


def latest_database():
    paths = [path for path in RUNS.glob("*/splot.db") if path.is_file()]
    if not paths:
        raise FileNotFoundError("No runs/*/splot.db found; run biomedical_compare.py first")
    return max(paths, key=lambda path: path.stat().st_mtime)


def relevance_metrics(ranked, labels):
    relevant = {doc_id for doc_id, grade in labels.items() if grade > 0}
    recall = len(set(ranked[:K]) & relevant) / len(relevant) if relevant else 0.0

    dcg = sum(
        (2 ** labels.get(doc_id, 0) - 1) / math.log2(position + 2)
        for position, doc_id in enumerate(ranked[:K])
    )
    ideal = sorted((grade for grade in labels.values() if grade > 0), reverse=True)[:K]
    idcg = sum(
        (2 ** grade - 1) / math.log2(position + 2)
        for position, grade in enumerate(ideal)
    )
    return recall, dcg / idcg if idcg else 0.0


def paired_ci(left, right, seed=42):
    """95% paired bootstrap CI for the mean nDCG difference, left - right."""
    if len(left) != len(right) or not left:
        raise ValueError("Expected nonempty, paired per-query metric arrays")
    differences = [a - b for a, b in zip(left, right)]
    rng = random.Random(seed)
    estimates = sorted(
        statistics.fmean(rng.choices(differences, k=len(differences)))
        for _ in range(BOOTSTRAP_SAMPLES)
    )
    lower = estimates[int(0.025 * BOOTSTRAP_SAMPLES)]
    upper = estimates[int(0.975 * BOOTSTRAP_SAMPLES)]
    return statistics.fmean(differences), lower, upper


def benchmark(name, search_fn, query_ids, queries, vectors, qrels):
    # Warm the index/SQLite caches before timed queries.
    for i in range(min(3, len(query_ids))):
        search_fn(vectors[i], queries[query_ids[i]])

    per_query = []
    for i, (qid, vector) in enumerate(zip(query_ids, vectors), 1):
        start = time.perf_counter()
        hits = search_fn(vector, queries[qid])
        latency_ms = (time.perf_counter() - start) * 1000
        ranked_ids = [item["id"] for item in hits]
        recall, ndcg = relevance_metrics(ranked_ids, qrels[qid])
        per_query.append({
            "query_id": qid,
            "method": name,
            "recall_at_10": recall,
            "ndcg_at_10": ndcg,
            "latency_ms": latency_ms,
            "result_ids": json.dumps(ranked_ids),
        })
        if i % 50 == 0 or i == len(query_ids):
            print(f"{name}: {i}/{len(query_ids)} queries", flush=True)

    latencies = sorted(row["latency_ms"] for row in per_query)
    percentile = lambda p: latencies[int((len(latencies) - 1) * p)]
    summary = {
        "method": name,
        "queries": len(per_query),
        "recall_at_10": statistics.fmean(row["recall_at_10"] for row in per_query),
        "ndcg_at_10": statistics.fmean(row["ndcg_at_10"] for row in per_query),
        "latency_p50_ms": statistics.median(latencies),
        "latency_p95_ms": percentile(0.95),
    }
    print(
        f"{name}: Recall@10={summary['recall_at_10']:.4f}, "
        f"nDCG@10={summary['ndcg_at_10']:.4f}, "
        f"p50={summary['latency_p50_ms']:.2f} ms, "
        f"p95={summary['latency_p95_ms']:.2f} ms",
        flush=True,
    )
    return per_query, summary


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    db_path = latest_database()
    queries, qrels, query_ids = load_queries_and_labels()
    print(f"Existing database: {db_path}", flush=True)
    print(f"Test queries: {len(query_ids)}", flush=True)
    print(f"Embedding model: {MODEL}", flush=True)

    model = SentenceTransformer(MODEL)
    query_vectors = model.encode(
        [queries[qid] for qid in query_ids],
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    query_vectors = [vector.tolist() for vector in query_vectors]

    with SplotDB(str(db_path)) as db:
        status = db.hnsw_status(COLLECTION)
        if not status["fresh"]:
            raise RuntimeError("HNSW index is stale or missing; stop instead of silently changing baselines")

        space = embedding_space_id(MODEL, db.dimensions(COLLECTION))
        methods = {
            "HNSW": lambda vector, text: db.search_approx(
                COLLECTION, vector, limit=K, ef_search=EF_SEARCH, embedding_space=space
            ),
            "BM25": lambda vector, text: db.search_keyword(
                COLLECTION, text, limit=K
            ),
            "HYBRID": lambda vector, text: db.search_hybrid(
                COLLECTION, vector, text, limit=K,
                vector_weight=VECTOR_WEIGHT,
                graph_weight=0.0,
                expand_graph=False,
                ef_search=EF_SEARCH,
                embedding_space=space,
            ),
            "HYBRID_BALANCED": lambda vector, text: db.search_hybrid(
                COLLECTION, vector, text, limit=K,
                vector_weight=BALANCED_VECTOR_WEIGHT,
                graph_weight=0.0,
                expand_graph=False,
                ef_search=EF_SEARCH,
                embedding_space=space,
            ),
            "HYBRID_GUARD_1": lambda vector, text: db.search_hybrid(
                COLLECTION, vector, text, limit=K,
                vector_weight=VECTOR_WEIGHT,
                min_keyword_results=MIN_KEYWORD_RESULTS,
                graph_weight=0.0,
                expand_graph=False,
                ef_search=EF_SEARCH,
                embedding_space=space,
            ),
        }

        all_rows = []
        summaries = []
        for name, fn in methods.items():
            rows, summary = benchmark(name, fn, query_ids, queries, query_vectors, qrels)
            all_rows.extend(rows)
            summaries.append(summary)

    by_method = {
        name: [row["ndcg_at_10"] for row in all_rows if row["method"] == name]
        for name in methods
    }
    for candidate in ("HYBRID", "HYBRID_BALANCED", "HYBRID_GUARD_1"):
        for baseline in ("HNSW", "BM25", "HYBRID"):
            if candidate == baseline:
                continue
            difference, low, high = paired_ci(by_method[candidate], by_method[baseline])
            print(
                f"{candidate} - {baseline}: ΔnDCG@10={difference:+.4f}, "
                f"paired bootstrap 95% CI [{low:+.4f}, {high:+.4f}]",
                flush=True,
            )

    # Focused regression cases: show whether lexical-only relevant candidates
    # survive fusion. All relevance scores come from the existing test labels.
    case_ids = ("PLAIN-1473", "PLAIN-441", "PLAIN-344", "PLAIN-2081")
    for qid in case_ids:
        if qid not in query_ids:
            continue
        print(f"\n{qid}: {queries[qid]}", flush=True)
        for name in methods:
            match = next(row for row in all_rows if row["query_id"] == qid and row["method"] == name)
            print(f"  {name}: nDCG@10={match['ndcg_at_10']:.4f}, "
                  f"top={json.loads(match['result_ids'])[:3]}", flush=True)

    out_dir = RUNS / ("hybrid_eval_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_csv(out_dir / "hybrid_summary.csv", summaries)
    save_csv(out_dir / "hybrid_per_query.csv", all_rows)
    (out_dir / "experiment.json").write_text(json.dumps({
        "dataset": "BEIR/NFCorpus", "split": "test",
        "existing_splot_db": str(db_path),
        "embedding_model": MODEL,
        "top_k": K,
        "ef_search": EF_SEARCH,
        "vector_weight": VECTOR_WEIGHT,
        "balanced_vector_weight": BALANCED_VECTOR_WEIGHT,
        "min_keyword_results_guard": MIN_KEYWORD_RESULTS,
        "methods": list(methods),
        "methodology_note": "Prespecified ablations on test: do not select hyperparameters based on these results; confirm on independent data.",
        "graph_weight": 0.0,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
    }, indent=2), encoding="utf-8")
    print(f"\nResults saved to: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
