# SplotDB

A local research prototype: SQLite, vector search (exact and HNSW),
BM25, relations between documents, and tools for analysing PubMed abstracts.
Library version: 0.3.0. The versions of the Clinical Evidence, PICO and benchmark
tools are independent of the library version.

## Installation

**Python 3.10 or newer** with SQLite that supports FTS5 is required.
Check `python3 --version`; the system Python on macOS may be older.
If you already have the project environment, activate it with `source .venv/bin/activate`.
In a new environment, run the commands below from the project directory, using
a supported interpreter version:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python tools/run_tests.py
```

The core and the offline tests do not require models or additional runtime packages.
Optionally:

```bash
python -m pip install -e '.[fast]'        # HNSW speed-up via NumPy
python -m pip install -e '.[ml]'          # embeddings and NLI/MedCPT models
python -m pip install -e '.[ml,compare]'  # additionally Chroma and Qdrant
```

The test command covers `tests/` and the separate blind audit suite.
The tests use local source/fixture files; they do not download models or data.
The tools in `tools/`, the benchmarks and the data are run from a copy of the project;
the wheel package contains the `splotdb` library and its server.

## Library and API

```python
from splotdb import SplotDB, hash_embed

with SplotDB("example.db") as db:
    db.create_collection("papers", dimensions=128)
    db.upsert("papers", "1", "Cell metabolism", hash_embed("Cell metabolism"),
              {"source": "example"})
    db.build_hnsw("papers")
    hits = db.search_hybrid("papers", hash_embed("cell"), "cell", limit=5,
                            min_keyword_results=1)
    print(hits)
```

`hash_embed` is a deterministic word representation for demonstration purposes.
Semantic search requires embeddings from a model. After documents are changed
via `upsert` or `delete`, HNSW has to be rebuilt. `update_metadata` replaces
only the metadata, keeping the vector and the index up to date. ANN and hybrid search
read a consistent snapshot during concurrent writes from a separate SQLite connection.
Sharing a single instance between threads still requires an external lock. The filter `{ "field": null }`
in the API matches an explicit `null`, not documents that lack the field.

```bash
python -m splotdb.server --db example.db --port 8765
# After installation this also works: splotdb-server --db example.db
```

Basic endpoints: `GET /health`, `/collections`, `/documents`, `/stats`,
`/neighbors`, `/indexes/hnsw`; `POST /collections`, `/documents`, `/links`,
`/indexes/hnsw`, `/search`, `/search/approx`, `/search/keyword`, `/search/hybrid`;
`DELETE /documents`. POST/DELETE requests require `Content-Type: application/json`.
The body limit is 2 MiB. The API rejects foreign Origin headers; without a token it requires
a local Host. When listening beyond localhost, `--token` and the
`Authorization: Bearer TOKEN` header are required. This is a development server without TLS.

Exact search scans the collection but keeps only the top-k results.
Metadata filters in ANN fall back to exact search. HNSW is
approximate and keeps the graph and the vectors in memory. BM25 scores use
the statistics of the FTS table shared across collections. Fusion scores are not probabilities.

## PubMed and evidence analysis

```bash
python tools/splotdb_pubmed_ingest_v01.py inspect
python tools/splotdb_clinical_evidence_v02.py \
  --papers data/pubmed_pilot/papers.jsonl --output runs/clinical_new_audit
python tools/splotdb_live_clinical_v02.py --prepare-only
python tools/splotdb_live_clinical_v02.py --serve --device auto
```

Clinical Evidence interface: `http://127.0.0.1:8768`.
Live mode requires a local PubMed database with an up-to-date HNSW index and the checkpoints given
by `--detector` and `--stance`. `--prepare-only` checks the files and the index;
it does not confirm that the weights can be loaded. The first model run may
require downloading their files. The server analyses a copy of the SQLite database; the audit
output directory must be new.

Indexing also updates changed metadata in the JSONL when the
title and abstract are identical, without recomputing embeddings. `fetch` still adds
new PMIDs; fetching again does not automatically replace existing records.
The `refresh` command refreshes the stored PMIDs into a **new file**, preserving the source
and marking records that could not be refreshed. The guide below
also describes re-indexing and reviewing annotations after a text change.

| Area | Documentation |
| --- | --- |
| PubMed fetching and index | [PubMed pilot](README_PUBMED_PILOT.md) |
| Study type and abstract result | [Clinical Evidence v0.2](README_CLINICAL_EVIDENCE_v02.md) |
| Number extraction | [Quantitative Evidence v0.2](README_QUANTITATIVE_EVIDENCE_v02.md) |
| Linking statistics | [Outcome Linking](README_OUTCOME_LINKING_v01.md) |
| PICO review | [PICO Review](README_PICO_REVIEW_v01.md) |
| Recovering additional estimates | [Effect Recovery](README_EFFECT_RECOVERY_v01.md) |
| Evaluation and label provenance | [Evidence Evaluation](README_evidence_evaluation_v03.md) |
| Blind audit | [Blind Audit](splotdb_blind_evidence_audit_v02/README_splotdb_blind_audit_v02.md) |

Older ZIP unpacking instructions describe historical updates.
In a complete copy of the project these packages do not need to be unpacked again.

## Data and evidence integrity (P0 audit fixes, December 2026)

Behaviour changes you need to know about when working with existing databases and files. Old databases migrate automatically on first open; new columns get the value NULL.

- **Embedding space.** `create_collection(name, dims, embedding_space=...)` records which model the vectors come from. The identifier is built by `splotdb.embedding_space_id(model, dims)`, e.g. `sentence-transformers/all-MiniLM-L6-v2#dim=384;norm=l2`.
  - If `upsert` and searches pass `embedding_space=`, vectors from a different space with the same dimension are rejected (HTTP 400). A call without the parameter still goes through.
  - The space is recorded by: PubMed ingest, the SciFact index build (`benchmark_scifact_biomedical`) and `biomedical_compare`.
  - The space is checked by: Live PubMed, Live Evidence and the benchmarks that query the SciFact index.
  - Existing collections without a recorded space keep working. They will get a space at the next `index` or index rebuild.
- **Metadata filters** compare types as in JSON: `True` is no longer equal to `1`, and `False` is not equal to `0`.
- **Evidence relations.**
  - An edge remembers the content hashes of both documents. After the content of either one changes, it is marked `stale: true` and does not affect ranking.
  - The `graph_weight` bonus is granted only by a positive relation (`supports`, `corroborates`, `replicates`, `confirms`) with `properties["verification"]` equal to `curated` or `verified`.
  - Edges without verification, including all edges created before this version, serve only as explanation. To restore the bonus, they have to be added again via `connect()` after checking.
  - `linked_from` and `evidence_links` report `direction`, `verified` and `stale`. The `graph_bonus` signal means the bonus actually took effect.
- **HNSW.** Every rebuild increments the index generation, so other connections stop using the old cache. A missing index and a stale index have separate exceptions: `HNSWIndexMissing` and `HNSWIndexStale`.
- **FTS5** recomputes the index only when the text, identifier or collection changes; a metadata-only change does not touch it.
- **PubMed ingest.**
  - The database records the actual model identity together with a space fingerprint (the embedding of a fixed test sentence). A model with the same name but changed weights will be rejected.
  - A duplicated PMID in the NCBI response is reported, and if its copies differ, it aborts the refresh.
  - A change in retraction status or publication types requires re-reviewing annotations and is recorded in `source_refresh.evidence_invalidated`.
- **Live Evidence (SciFact)** checks at startup whether the set of IDs and texts in the corpus matches the database, and verifies the hashes from the manifest. The path given in `--manifest` must exist.
- **New tool versions.** The previous versions remain unchanged, because their results are pinned by hashes.
  - `splotdb_pico_review_v02.py` requires an unambiguous quote. When there are multiple occurrences, `start` must be given.
  - `splotdb_outcome_linking_v02.py` computes `estimate_validity` against the interval actually attached and supports the kinds from Quantitative Evidence v0.3.

## Reproducible benchmarks

Importing `biomedical_compare` and `diagnose_splot` does not run models, downloads
or writes. Input check and local index diagnostics:

```bash
python benchmarks/biomedical_compare.py --prepare-only
python benchmarks/diagnose_splot.py --db runs/scifact_index/splot.db \
  --collection scifact --query-file data/scifact/queries.jsonl --prepare-only
python benchmarks/diagnose_splot.py --db runs/scifact_index/splot.db \
  --collection scifact --query-file data/scifact/queries.jsonl \
  --offline --output runs/scifact_diagnostics_new.json
```

The diagnostics work on a temporary copy of the SQLite database that includes the WAL. The database comparison
is run with `python benchmarks/biomedical_compare.py --offline`;
the missing NFCorpus dataset can be downloaded with an explicit `--download`.
`--offline` applies to the model, and `--prepare-only` neither downloads nor writes files.
Both tools accept the model `--revision` and record package versions, parameters
and the SHA-256 of the input. An unknown model revision is recorded as `null`.
Results go to a new file or directory; existing results are protected.
The comparison uses different engine configurations (Qdrant runs in memory),
so it is not a controlled comparison of identical HNSW indexes.

[Constraints macOS ARM64 / Python 3.14](requirements/macos-arm64-py314.txt)
record the dependency versions of the current, checked environment. They can be applied
with `python -m pip install -e '.[ml,compare]' -c requirements/macos-arm64-py314.txt`.
This is a record of a specific platform, not a universal lockfile; a clean installation
from these constraints has not yet been verified.

## Limitations and maintenance

Model predictions and extraction rules do not establish clinical truth.
`NOT_ANNOTATED`, `UNCERTAIN` and `INSUFFICIENT_EVIDENCE` have different meanings;
the absence of a label must not be equated with a negative result. SciFact/HealthVer
have been analysed many times; historical metrics are exploratory.
Separate, independent data are needed to assess quality and calibration.

Production code, experimental scripts and historical artefacts remain
separate parts of this prototype. `runs/` contains databases and checkpoints,
`data/` corpora, `reports/` analysis results. Do not delete them during updates.
After a code change, a running server has to be restarted.

Technical audit and list of fixes: [report of 2026-12-04](reports/project_audit_20261204/audit.txt).
Further fixes and verification: [report of 2026-12-05](reports/project_followup_20261205/audit.txt).
