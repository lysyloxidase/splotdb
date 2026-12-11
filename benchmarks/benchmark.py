"""Repeatable synthetic benchmark; run: python benchmarks/benchmark.py."""

from pathlib import Path
import random
import statistics
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from splotdb import SplotDB


def main() -> None:
    seed, size, dimensions, k, query_count = 42, 1000, 32, 5, 50
    rng = random.Random(seed)
    corpus = [[rng.gauss(0, 1) for _ in range(dimensions)] for _ in range(size)]
    queries = [
        [component + rng.gauss(0, 0.25) for component in corpus[rng.randrange(size)]]
        for _ in range(query_count)
    ]
    with tempfile.TemporaryDirectory() as directory:
        with SplotDB(Path(directory) / "bench.db") as db:
            db.create_collection("bench", dimensions)
            for i, vector in enumerate(corpus):
                db.upsert("bench", f"v{i:05}", "synthetic", vector)

            began = time.perf_counter()
            db.build_hnsw("bench", m=16, ef_construction=100, seed=seed)
            build_seconds = time.perf_counter() - began

            # Warm ANN cache; do not mix cold-load time with per-query latency.
            db.search_approx("bench", queries[0], limit=k, ef_search=64)
            exact_latencies, approx_latencies, recall = [], [], []
            for vector in queries:
                began = time.perf_counter()
                exact = db.search("bench", vector, limit=k)
                exact_latencies.append((time.perf_counter() - began) * 1000)

                began = time.perf_counter()
                approximate = db.search_approx("bench", vector, limit=k, ef_search=64)
                approx_latencies.append((time.perf_counter() - began) * 1000)
                recall.append(len({v["id"] for v in exact} & {v["id"] for v in approximate}) / k)

    print("SplotDB v0.3 | SYNTHETIC (not production) benchmark")
    print(f"dataset={size} vectors, dimensions={dimensions}, queries={query_count}, seed={seed}")
    print(f"HNSW m=16, ef_construction=100, ef_search=64, top_k={k}")
    print(f"build_time_s={build_seconds:.3f}")
    print(f"mean_recall_at_{k}={statistics.mean(recall):.3f}")
    print(f"exact_median_ms={statistics.median(exact_latencies):.3f}")
    print(f"hnsw_median_ms={statistics.median(approx_latencies):.3f}")
    print("Cold-load and HTTP/network latency excluded. Results depend on hardware and dataset.")


if __name__ == "__main__":
    main()
