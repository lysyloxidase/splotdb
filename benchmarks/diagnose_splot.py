"""Profile exact/HNSW retrieval on a private snapshot of an explicitly chosen DB."""

import argparse
import cProfile
import json
from pathlib import Path
import pstats
import statistics
import tempfile
import time


def diagnose_vectors(db, collection, vectors, *, k=10, ef_search=128, profile=False):
    """Measure supplied queries without downloading a model or modifying the DB."""
    if not vectors or isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 1000:
        raise ValueError('Nonempty queries and k=1..1000 required')
    if not db.stats(collection)['documents']:
        raise ValueError('Collection is empty')
    db.search_approx(collection, vectors[0], limit=k, ef_search=ef_search)
    exact_times, approx_times, overlaps = [], [], []
    for vector in vectors:
        start = time.perf_counter()
        exact = db.search(collection, vector, limit=k)
        exact_times.append((time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        approx = db.search_approx(collection, vector, limit=k, ef_search=ef_search)
        approx_times.append((time.perf_counter() - start) * 1000)
        exact_ids = {row['id'] for row in exact}
        overlaps.append(len(exact_ids & {row['id'] for row in approx}) / len(exact_ids))
    if profile:
        profiler = cProfile.Profile()
        profiler.enable()
        try:
            for vector in vectors[:10]:
                db.search_approx(collection, vector, limit=k, ef_search=ef_search)
        finally:
            profiler.disable()
        pstats.Stats(profiler).sort_stats('cumtime').print_stats(12)
    return {'queries': len(vectors), 'k': k, 'ef_search': ef_search,
            'exact_median_ms': statistics.median(exact_times),
            'hnsw_median_ms': statistics.median(approx_times),
            'hnsw_recall_at_k_vs_exact': statistics.mean(overlaps)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', type=Path, required=True)
    parser.add_argument('--collection', default='nfcorpus')
    parser.add_argument('--query-file', type=Path, default=Path('data/nfcorpus/queries.jsonl'))
    parser.add_argument('--queries', type=int, default=30)
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument('--ef-search', type=int, default=128)
    parser.add_argument('--model', default='sentence-transformers/all-MiniLM-L6-v2')
    parser.add_argument('--revision', help='Model commit or tag')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--output', type=Path, help='New JSON report; existing files are preserved')
    args = parser.parse_args(argv)
    if args.queries < 1 or not 1 <= args.k <= 1000 or not 1 <= args.ef_search <= 10000:
        parser.error('queries must be positive, k=1..1000, ef-search=1..10000')
    if not args.db.is_file():
        raise FileNotFoundError(args.db)
    if args.output is not None and args.output.exists():
        raise FileExistsError(args.output)
    queries = []
    with args.query_file.open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            text = json.loads(line).get('text')
            if not isinstance(text, str) or not text.strip():
                raise ValueError('Query text must be a nonempty string')
            queries.append(text)
            if len(queries) == args.queries:
                break
    if not queries:
        raise ValueError('Query file is empty')
    from splotdb.storage import readonly_connection, sqlite_snapshot, file_sha256, atomic_write_jsonl
    with readonly_connection(args.db) as source:
        state = source.execute(
            'SELECT c.dimensions, c.revision, i.revision FROM collections c '
            'LEFT JOIN hnsw_indexes i ON i.collection=c.name WHERE c.name=?',
            (args.collection,)).fetchone()
        if state is None or state[1] != state[2]:
            raise ValueError('Collection is missing or its HNSW index is absent/stale')
    if args.prepare_only:
        print(f'OK: {len(queries)} queries; fresh index; no models, snapshots or writes')
        return
    from splotdb import SplotDB
    from splotdb.provenance import experiment_manifest
    from sentence_transformers import SentenceTransformer
    with tempfile.TemporaryDirectory(prefix='splotdb_diagnose_') as directory:
        snapshot = Path(directory) / 'snapshot.db'
        sqlite_snapshot(args.db, snapshot)
        snapshot_hash = file_sha256(snapshot)
        model = SentenceTransformer(args.model, revision=args.revision, local_files_only=args.offline)
        vectors = model.encode(queries, normalize_embeddings=True, show_progress_bar=True)
        if len(vectors) != len(queries):
            raise ValueError('Embedding count differs from query count')
        vectors = [v.tolist() if hasattr(v, 'tolist') else list(v) for v in vectors]
        with SplotDB(snapshot) as db:
            result = diagnose_vectors(db, args.collection, vectors, k=args.k,
                                      ef_search=args.ef_search, profile=args.profile)
        manifest = experiment_manifest([args.query_file],
            settings={'collection': args.collection, 'queries': len(queries), 'k': args.k, 'ef_search': args.ef_search},
            models={'embedding': {'name': args.model, 'requested_revision': args.revision,
                    'resolved_revision': getattr(model[0].auto_model.config, '_commit_hash', None)}})
        result.update(source_db=str(args.db), source_snapshot_sha256=snapshot_hash, experiment=manifest)
    if args.output is not None:
        # A single JSON object is valid JSON and also a one-record JSONL file.
        atomic_write_jsonl(args.output, [result], overwrite=False)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()
