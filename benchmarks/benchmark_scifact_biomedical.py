"""Independent BEIR/SciFact retrieval evaluation for SplotDB.

Run from the existing splotdb_project root:
    python benchmarks/benchmark_scifact_biomedical.py

No graph edges are created. BEIR relevance labels identify relevant articles;
they do not state whether each article supports or refutes a claim.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import statistics
import time
import urllib.request
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


DATA_ROOT = Path("data")
DATASET_DIR = DATA_ROOT / "scifact"
ARCHIVE_PATH = DATA_ROOT / "scifact.zip"
DATASET_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
DATASET_MD5 = "5f7d1de60b170fc8027bb7898e2efca1"

INDEX_ROOT = Path("runs") / "scifact_index"
RUNS_ROOT = Path("runs")
COLLECTION = "scifact"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
K = 10
EF_SEARCH = 128
M = 16
EF_CONSTRUCTION = 100
BOOTSTRAP_SAMPLES = 2000
SEED = 42


def checksum(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract(archive: zipfile.ZipFile, destination: Path) -> None:
    """Reject archive members escaping the dataset directory."""
    root = destination.resolve()
    for member in archive.infolist():
        target = (destination / member.filename).resolve()
        if target != root and root not in target.parents:
            raise ValueError(f"Unsafe path in SciFact archive: {member.filename}")
    archive.extractall(destination)


def ensure_dataset() -> None:
    required = (DATASET_DIR / "corpus.jsonl", DATASET_DIR / "queries.jsonl",
                DATASET_DIR / "qrels" / "test.tsv")
    if all(path.is_file() for path in required):
        print(f"Using existing SciFact data: {DATASET_DIR}", flush=True)
        return

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE_PATH.exists():
        temporary = ARCHIVE_PATH.with_suffix(".zip.download")
        print(f"Downloading SciFact from the BEIR dataset mirror to {ARCHIVE_PATH}", flush=True)
        with urllib.request.urlopen(DATASET_URL, timeout=120) as response:
            with temporary.open("wb") as output:
                total_bytes = 0
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    total_bytes += len(chunk)
                    if total_bytes % (5 * 1024 * 1024) < len(chunk):
                        print(f"Downloaded {total_bytes / 1024**2:.1f} MiB", flush=True)
        temporary.replace(ARCHIVE_PATH)

    actual_md5 = checksum(ARCHIVE_PATH, "md5")
    if actual_md5 != DATASET_MD5:
        raise RuntimeError(
            f"SciFact archive checksum mismatch: {actual_md5}. "
            "Keep the file for inspection; download a verified copy before continuing."
        )

    with zipfile.ZipFile(ARCHIVE_PATH) as archive:
        safe_extract(archive, DATA_ROOT)
    if not all(path.is_file() for path in required):
        raise FileNotFoundError("SciFact archive did not contain the expected BEIR files")
    print("SciFact downloaded and SHA/MD5 source integrity check passed.", flush=True)


def jsonl_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_scifact(path: Path = DATASET_DIR):
    corpus = jsonl_records(path / "corpus.jsonl")
    query_rows = jsonl_records(path / "queries.jsonl")
    documents = {str(row["_id"]): row for row in corpus}
    queries = {str(row["_id"]): str(row["text"]) for row in query_rows}
    if len(documents) != len(corpus) or len(queries) != len(query_rows):
        raise ValueError("Duplicate document or query IDs in the SciFact dataset")

    qrels = defaultdict(dict)
    with (path / "qrels" / "test.tsv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            query_id, document_id = row["query-id"], row["corpus-id"]
            grade = int(row["score"])
            if grade < 0:
                raise ValueError(f"Negative relevance grade for {query_id}")
            qrels[query_id][document_id] = grade

    query_ids = sorted(query_id for query_id in qrels if query_id in queries)
    if not documents or not query_ids:
        raise ValueError("Empty SciFact corpus or test relevance labels")
    missing = {(query_id, document_id)
               for query_id in query_ids
               for document_id, grade in qrels[query_id].items()
               if grade > 0 and document_id not in documents}
    if missing:
        raise ValueError(f"Missing relevant articles in corpus: {list(sorted(missing))[:3]}")
    return documents, queries, qrels, query_ids


def text_for_embedding(article: dict) -> str:
    return "\n".join(part for part in (str(article.get("title") or "").strip(),
                                      str(article.get("text") or "").strip()) if part)


def ensure_index(db, documents, model) -> None:
    from splotdb import embedding_space_id
    INDEX_ROOT.mkdir(parents=True, exist_ok=True)
    dimensions = model.get_sentence_embedding_dimension()
    if not isinstance(dimensions, int) or dimensions < 1:
        raise RuntimeError("Embedding model did not expose a valid vector dimension")
    db.create_collection(COLLECTION, dimensions, embedding_space=embedding_space_id(MODEL_NAME, dimensions))

    current_spec = {
        "corpus_sha256": checksum(DATASET_DIR / "corpus.jsonl"),
        "embedding_model": MODEL_NAME,
        "documents": len(documents),
        "dimensions": dimensions,
        "hnsw_m": M,
        "hnsw_ef_construction": EF_CONSTRUCTION,
    }
    manifest_path = INDEX_ROOT / "index_manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != current_spec:
            raise RuntimeError(
                "Cached SciFact index was built for different data or settings. "
                "Move runs/scifact_index aside before creating a fresh index."
            )
    else:
        count = db.stats(COLLECTION)["documents"]
        if count:
            raise RuntimeError("Index contains documents but has no manifest; inspect it before reuse")
        manifest_path.write_text(json.dumps(current_spec, indent=2), encoding="utf-8")

    total = db.stats(COLLECTION)["documents"]
    if total > len(documents):
        raise RuntimeError("Cached SciFact index has more documents than the source corpus")
    if total < len(documents):
        missing_ids = []
        for document_id in sorted(documents):
            try:
                db.get(COLLECTION, document_id)
            except KeyError:
                missing_ids.append(document_id)
        print(f"Encoding and indexing {len(missing_ids)} SciFact articles", flush=True)
        texts = [text_for_embedding(documents[document_id]) for document_id in missing_ids]
        vectors = model.encode(texts, batch_size=32, normalize_embeddings=True,
                               show_progress_bar=True)
        for i, (document_id, text, vector) in enumerate(zip(missing_ids, texts, vectors), 1):
            db.upsert(COLLECTION, document_id, text, vector.tolist(),
                      {"source": "BEIR/SciFact"}, embedding_space=embedding_space_id(MODEL_NAME, dimensions))
            if i % 250 == 0 or i == len(missing_ids):
                print(f"Indexed {i}/{len(missing_ids)} articles", flush=True)

    if db.stats(COLLECTION)["documents"] != len(documents):
        raise RuntimeError("SciFact document count does not match source corpus")
    if not db.hnsw_status(COLLECTION)["fresh"]:
        print("Building HNSW index. This can take several minutes...", flush=True)
        start = time.perf_counter()
        db.build_hnsw(COLLECTION, m=M, ef_construction=EF_CONSTRUCTION, seed=SEED)
        print(f"HNSW built in {time.perf_counter() - start:.1f} s", flush=True)
    else:
        print("Reusing fresh SciFact HNSW index", flush=True)


def relevance_metrics(ranked: list[str], labels: dict, k: int = K) -> tuple[float, float]:
    relevant = {document_id for document_id, grade in labels.items() if grade > 0}
    recall = len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0
    dcg = sum((2 ** labels.get(document_id, 0) - 1) / math.log2(position + 2)
              for position, document_id in enumerate(ranked[:k]))
    ideal = sorted((grade for grade in labels.values() if grade > 0), reverse=True)[:k]
    ideal_dcg = sum((2 ** grade - 1) / math.log2(position + 2)
                    for position, grade in enumerate(ideal))
    return recall, dcg / ideal_dcg if ideal_dcg else 0.0


def paired_bootstrap(left: list[float], right: list[float]) -> tuple[float, float, float]:
    if len(left) != len(right) or not left:
        raise ValueError("Paired bootstrap needs equal, non-empty arrays")
    differences = [a - b for a, b in zip(left, right)]
    rng = random.Random(SEED)
    estimates = sorted(statistics.fmean(rng.choices(differences, k=len(differences)))
                       for _ in range(BOOTSTRAP_SAMPLES))
    return (statistics.fmean(differences),
            estimates[int(0.025 * BOOTSTRAP_SAMPLES)],
            estimates[int(0.975 * BOOTSTRAP_SAMPLES)])


def summarize(rows: list[dict], method: str) -> dict:
    latencies = sorted(row["latency_ms"] for row in rows)
    return {
        "method": method,
        "queries": len(rows),
        "recall_at_10": statistics.fmean(row["recall_at_10"] for row in rows),
        "ndcg_at_10": statistics.fmean(row["ndcg_at_10"] for row in rows),
        "latency_p50_ms": statistics.median(latencies),
        "latency_p95_ms": latencies[math.ceil(0.95 * len(latencies)) - 1],
    }


def measure_methods(db, queries, qrels, query_ids, vectors):
    from splotdb import embedding_space_id
    # The space of the query vectors, checked by the database against the indexed collection.
    space = embedding_space_id(MODEL_NAME, len(vectors[0])) if vectors else None
    methods = {
        "HNSW": lambda vector, text: db.search_approx(
            COLLECTION, vector, limit=K, ef_search=EF_SEARCH, embedding_space=space),
        "BM25": lambda vector, text: db.search_keyword(
            COLLECTION, text, limit=K),
        "HYBRID_70_30": lambda vector, text: db.search_hybrid(
            COLLECTION, vector, text, limit=K, vector_weight=0.7,
            graph_weight=0.0, expand_graph=False, ef_search=EF_SEARCH, embedding_space=space),
        "HYBRID_50_50": lambda vector, text: db.search_hybrid(
            COLLECTION, vector, text, limit=K, vector_weight=0.5,
            graph_weight=0.0, expand_graph=False, ef_search=EF_SEARCH, embedding_space=space),
    }
    for name, fn in methods.items():
        for i in range(min(3, len(query_ids))):
            fn(vectors[i], queries[query_ids[i]])
        print(f"Warmed {name}", flush=True)

    rows_by_method = {name: [] for name in methods}
    rng = random.Random(SEED)
    for i, (query_id, vector) in enumerate(zip(query_ids, vectors), 1):
        order = list(methods)
        rng.shuffle(order)  # Interleave methods to reduce sequential-cache bias.
        for name in order:
            started = time.perf_counter()
            hits = methods[name](vector, queries[query_id])
            elapsed_ms = 1000 * (time.perf_counter() - started)
            ids = [hit["id"] for hit in hits]
            recall, ndcg = relevance_metrics(ids, qrels[query_id])
            rows_by_method[name].append({
                "query_id": query_id,
                "query_text": queries[query_id],
                "method": name,
                "recall_at_10": recall,
                "ndcg_at_10": ndcg,
                "latency_ms": elapsed_ms,
                "result_ids": json.dumps(ids),
            })
        if i % 25 == 0 or i == len(query_ids):
            print(f"Evaluated {i}/{len(query_ids)} scientific claims", flush=True)
    return rows_by_method


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    from sentence_transformers import SentenceTransformer
    from splotdb import SplotDB

    ensure_dataset()
    documents, queries, qrels, query_ids = load_scifact()
    print(f"Dataset: BEIR/SciFact | articles={len(documents)} | test claims={len(query_ids)}")
    print(f"Model: {MODEL_NAME} | graph disabled | top-{K}", flush=True)
    model = SentenceTransformer(MODEL_NAME)

    INDEX_ROOT.mkdir(parents=True, exist_ok=True)
    with SplotDB(str(INDEX_ROOT / "splot.db")) as db:
        ensure_index(db, documents, model)
        query_vectors = model.encode([queries[query_id] for query_id in query_ids],
                                     batch_size=32, normalize_embeddings=True,
                                     show_progress_bar=True)
        vectors = [vector.tolist() for vector in query_vectors]
        results = measure_methods(db, queries, qrels, query_ids, vectors)

    summaries = [summarize(rows, name) for name, rows in results.items()]
    print("\nSciFact RESULTS", flush=True)
    for row in summaries:
        print(f"{row['method']}: Recall@10={row['recall_at_10']:.4f}, "
              f"nDCG@10={row['ndcg_at_10']:.4f}, "
              f"p50={row['latency_p50_ms']:.2f} ms, "
              f"p95={row['latency_p95_ms']:.2f} ms", flush=True)

    comparisons = []
    for baseline in ("HNSW", "BM25", "HYBRID_70_30"):
        candidate = results["HYBRID_50_50"]
        reference = results[baseline]
        difference, low, high = paired_bootstrap(
            [row["ndcg_at_10"] for row in candidate],
            [row["ndcg_at_10"] for row in reference],
        )
        gains = sum(x["ndcg_at_10"] > y["ndcg_at_10"] + 1e-12
                    for x, y in zip(candidate, reference))
        losses = sum(x["ndcg_at_10"] + 1e-12 < y["ndcg_at_10"]
                     for x, y in zip(candidate, reference))
        comparison = {
            "candidate": "HYBRID_50_50", "baseline": baseline,
            "delta_ndcg_at_10": difference, "ci95_lower": low,
            "ci95_upper": high, "queries_improved": gains,
            "queries_worsened": losses,
            "queries_unchanged": len(candidate) - gains - losses,
        }
        comparisons.append(comparison)
        print(f"HYBRID_50_50 - {baseline}: delta nDCG@10={difference:+.4f} "
              f"CI95 [{low:+.4f}, {high:+.4f}], "
              f"improved={gains}, worsened={losses}", flush=True)

    output = RUNS_ROOT / ("scifact_eval_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"))
    output.mkdir(parents=True, exist_ok=False)
    save_csv(output / "summary.csv", summaries)
    save_csv(output / "per_query.csv", [row for rows in results.values() for row in rows])
    save_csv(output / "comparisons.csv", comparisons)
    (output / "experiment.json").write_text(json.dumps({
        "dataset": "BEIR/SciFact", "split": "test",
        "dataset_url": DATASET_URL,
        "dataset_corpus_sha256": checksum(DATASET_DIR / "corpus.jsonl"),
        "documents": len(documents), "test_queries": len(query_ids),
        "embedding_model": MODEL_NAME,
        "collection": COLLECTION, "index_database": str(INDEX_ROOT / "splot.db"),
        "top_k": K, "hnsw_ef_search": EF_SEARCH,
        "hnsw_m": M, "hnsw_ef_construction": EF_CONSTRUCTION,
        "methods": [row["method"] for row in summaries],
        "graph_weight": 0.0, "expand_graph": False,
        "timing_note": "Query embeddings excluded; methods interleaved in seed-42 shuffled order; one timed pass.",
        "methodology_note": "Fixed 70/30 and 50/50 weights from previous NFCorpus analysis; do not tune on SciFact test.",
        "label_note": "BEIR relevance qrels are not SUPPORTS/REFUTES stance labels.",
        "bootstrap_samples": BOOTSTRAP_SAMPLES, "random_seed": SEED,
    }, indent=2), encoding="utf-8")
    print(f"\nResults saved to: {output}", flush=True)


if __name__ == "__main__":
    main()
