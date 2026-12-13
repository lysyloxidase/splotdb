"""Compare local vector stores on NFCorpus; importing this module does no work."""

import argparse
import csv
import json
import math
import time
import urllib.request
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def read_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def evaluate(ranked_ids, relevance, k=10):
    relevant = {
        doc_id for doc_id, grade in relevance.items()
        if grade > 0
    }

    recall = (
        len(set(ranked_ids[:k]) & relevant) / len(relevant)
        if relevant else 0.0
    )

    dcg = sum(
        (2 ** relevance.get(doc_id, 0) - 1)
        / math.log2(rank + 2)
        for rank, doc_id in enumerate(ranked_ids[:k])
    )

    ideal_grades = sorted(
        relevance.values(), reverse=True
    )[:k]

    ideal_dcg = sum(
        (2 ** grade - 1) / math.log2(rank + 2)
        for rank, grade in enumerate(ideal_grades)
    )

    ndcg = dcg / ideal_dcg if ideal_dcg else 0.0

    return recall, ndcg


def benchmark(name, search_fn, query_ids, query_vectors, qrels):
    import numpy as np
    # Rozgrzewka
    search_fn(query_vectors[0])

    recalls, ndcgs, times = [], [], []

    for qid, vector in zip(query_ids, query_vectors):
        start = time.perf_counter()
        hits = search_fn(vector)
        times.append(
            (time.perf_counter() - start) * 1000
        )

        recall, ndcg = evaluate(hits, qrels[qid])
        recalls.append(recall)
        ndcgs.append(ndcg)

    result = {
        "database": name,
        "recall_at_10": float(np.mean(recalls)),
        "ndcg_at_10": float(np.mean(ndcgs)),
        "latency_p50_ms": float(np.percentile(times, 50)),
        "latency_p95_ms": float(np.percentile(times, 95)),
    }

    print(result)
    return result


def prepare_dataset(dataset_dir, *, download=False):
    required = [dataset_dir/'corpus.jsonl', dataset_dir/'queries.jsonl', dataset_dir/'qrels/test.tsv']
    if all(path.is_file() for path in required):
        return
    archive_path = dataset_dir.parent / 'nfcorpus.zip'
    if not archive_path.is_file():
        if not download:
            raise FileNotFoundError('Missing NFCorpus files; provide --data-dir or explicitly use --download')
        dataset_dir.parent.mkdir(parents=True, exist_ok=True)
        import tempfile
        import os
        fd, temporary = tempfile.mkstemp(prefix='.nfcorpus-', dir=dataset_dir.parent)
        try:
            with os.fdopen(fd, 'wb') as output:
                url = 'https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip'
                with urllib.request.urlopen(url, timeout=60) as response:
                    import shutil
                    shutil.copyfileobj(response, output)
            with zipfile.ZipFile(temporary) as archive:
                if archive.testzip() is not None:
                    raise ValueError('Corrupt NFCorpus archive')
            os.replace(temporary, archive_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    from benchmark_scifact_biomedical import safe_extract
    # The upstream archive contains a top-level nfcorpus directory.
    if dataset_dir.name != 'nfcorpus':
        raise ValueError('Archive extraction requires a target named nfcorpus')
    with zipfile.ZipFile(archive_path) as archive:
        safe_extract(archive, dataset_dir.parent)
    if not all(path.is_file() for path in required):
        raise FileNotFoundError('NFCorpus archive lacks required corpus/query/qrels files')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data/nfcorpus'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--model', default='sentence-transformers/all-MiniLM-L6-v2')
    parser.add_argument('--revision', help='Embedding model commit or tag; recorded with the resolved commit')
    parser.add_argument('--offline', action='store_true', help='Load model only from local cache')
    parser.add_argument('--download', action='store_true', help='Allow missing NFCorpus archive download')
    parser.add_argument('--prepare-only', action='store_true', help='Validate local input paths without writes or model loading')
    args = parser.parse_args(argv)
    dataset_dir = args.data_dir
    run_dir = args.output or Path('runs') / datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    if run_dir.exists():
        raise FileExistsError(run_dir)
    if args.prepare_only:
        for path in (dataset_dir/'corpus.jsonl', dataset_dir/'queries.jsonl', dataset_dir/'qrels/test.tsv'):
            if not path.is_file():
                raise FileNotFoundError(path)
        print('OK: local NFCorpus inputs found; no model loading or writes')
        return
    prepare_dataset(dataset_dir, download=args.download)
    import chromadb
    from chromadb.config import Settings
    from qdrant_client import QdrantClient, models
    from sentence_transformers import SentenceTransformer
    from splotdb import SplotDB, embedding_space_id
    from splotdb.provenance import experiment_manifest
    corpus = read_jsonl(dataset_dir / "corpus.jsonl")
    raw_queries = read_jsonl(dataset_dir / "queries.jsonl")

    queries = {item["_id"]: item["text"] for item in raw_queries}

    qrels = defaultdict(dict)

    with open(
        dataset_dir / "qrels" / "test.tsv",
        encoding="utf-8",
        newline=""
    ) as file:
        for row in csv.DictReader(file, delimiter="\t"):
            qrels[row["query-id"]][row["corpus-id"]] = int(
                row["score"]
            )

    doc_ids = [doc["_id"] for doc in corpus]

    texts = [
        ((doc.get("title") or "") + "\n" +
         (doc.get("text") or "")).strip()
        for doc in corpus
    ]

    query_ids = [qid for qid in queries if qid in qrels]


    if not doc_ids or not query_ids:
        raise ValueError('Empty corpus or no matched query/qrels pairs')

    # 2. Jeden model embeddingowy dla wszystkich baz
    model_name = args.model
    model = SentenceTransformer(model_name, revision=args.revision, local_files_only=args.offline)

    doc_vectors = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    query_vectors = model.encode(
        [queries[qid] for qid in query_ids],
        normalize_embeddings=True,
        show_progress_bar=True
    )

    dimension = doc_vectors.shape[1]

    if len(doc_vectors) != len(doc_ids) or len(query_vectors) != len(query_ids):
        raise ValueError('Embedding count differs from input count')
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = experiment_manifest(
        [dataset_dir/'corpus.jsonl', dataset_dir/'queries.jsonl', dataset_dir/'qrels/test.tsv'],
        settings={'top_k': 10, 'hnsw_m': 16, 'ef_construction': 100, 'ef_search': 128},
        models={'embedding': {'name': model_name, 'requested_revision': args.revision,
            'resolved_revision': getattr(model[0].auto_model.config, '_commit_hash', None)}})
    (run_dir/'experiment.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    def run_benchmark(name, search_fn):
        return benchmark(name, search_fn, query_ids, query_vectors, qrels)

    results = []


    # 4. SplotDB
    with SplotDB(str(run_dir / "splot.db")) as db:
        space = embedding_space_id(model_name, dimension)
        db.create_collection("nfcorpus", dimension, embedding_space=space)

        start = time.perf_counter()

        for doc_id, text, vector in zip(
            doc_ids, texts, doc_vectors
        ):
            db.upsert(
                "nfcorpus",
                doc_id,
                text,
                vector.tolist(),
                {"source": "BEIR/NFCorpus"},
                embedding_space=space,
            )

        db.build_hnsw(
            "nfcorpus",
            m=16,
            ef_construction=100
        )

        print("SplotDB indexing:", time.perf_counter() - start)

        results.append(run_benchmark(
            "SplotDB",
            lambda v: [
                hit["id"]
                for hit in db.search_approx(
                    "nfcorpus",
                    v.tolist(),
                    limit=10,
                    ef_search=128,
                    embedding_space=space
                )
            ]
        ))


    # 5. ChromaDB
    chroma_client = chromadb.PersistentClient(
        path=str(run_dir / "chroma"), settings=Settings(anonymized_telemetry=False)
    )

    collection = chroma_client.create_collection("nfcorpus", embedding_function=None)

    start = time.perf_counter()

    for i in range(0, len(doc_ids), 100):
        j = i + 100
        collection.add(
            ids=doc_ids[i:j],
            documents=texts[i:j],
            embeddings=doc_vectors[i:j].tolist()
        )

    print("ChromaDB indexing:", time.perf_counter() - start)

    results.append(run_benchmark(
        "ChromaDB",
        lambda v: collection.query(
            query_embeddings=[v.tolist()],
            n_results=10
        )["ids"][0]
    ))


    # 6. Qdrant - lokalny tryb pamięciowy
    qdrant = QdrantClient(":memory:")

    try:
        qdrant.create_collection(
            collection_name="nfcorpus",
            vectors_config=models.VectorParams(
                size=dimension,
                distance=models.Distance.COSINE
            )
        )

        start = time.perf_counter()

        for i in range(0, len(doc_ids), 100):
            j = min(i + 100, len(doc_ids))

            points = [
                models.PointStruct(
                    id=n,
                    vector=doc_vectors[n].tolist(),
                    payload={
                        "doc_id": doc_ids[n],
                        "text": texts[n]
                    }
                )
                for n in range(i, j)
            ]

            qdrant.upsert(
                collection_name="nfcorpus",
                points=points
            )

        print("Qdrant indexing:", time.perf_counter() - start)

        results.append(run_benchmark(
            "Qdrant-local",
            lambda v: [
                doc_ids[int(hit.id)]
                for hit in qdrant.query_points(
                    collection_name="nfcorpus",
                    query=v.tolist(),
                    limit=10
                ).points
            ]
        ))


        # 7. Zapis wyników
        with open(
            run_dir / "results.csv",
            "w",
            newline="",
            encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(results[0])
            )
            writer.writeheader()
            writer.writerows(results)

        print("Wyniki zapisane w:", run_dir / "results.csv")
    finally:
        qdrant.close()


if __name__ == '__main__':
    main()
