# SplotDB PubMed Pilot v0.1 — import and local Live Evidence

A new, **separate** PubMed index. It does not touch `runs/scifact_index/splot.db`. It does not download the whole of PubMed, only a limited sample of up to 500 records per query. It uses the **official NCBI E-utilities** (ESearch + EFetch). It stores the original PMID, DOI, title, abstract, year, fetch time, source and query. A missing annotation always means `NOT_ANNOTATED`.

## Installation

```bash
cd ~/Desktop/splotdb_project
source .venv/bin/activate
python -m pip install -e '.[ml]'
python -m unittest discover -s tests -p 'test_splotdb_pubmed_pilot_v01.py' -v
```

## 1. Fetch 100 abstracts

Enter your own real e-mail address (it is required by the NCBI access policies; **do not type it into this chat**). Substitute your address in the `export` command below. Do not use an example address.

```bash
export NCBI_EMAIL='YOUR_REAL_EMAIL_ADDRESS'

python tools/splotdb_pubmed_ingest_v01.py fetch \
  --query 'amyotrophic lateral sclerosis AND mitochondria' \
  --max-results 100 --prepare-only

python tools/splotdb_pubmed_ingest_v01.py fetch \
  --query 'amyotrophic lateral sclerosis AND mitochondria' \
  --max-results 100
```

NCBI: a limit of 3 requests/s without an API key, 10/s with a key. This script is deliberately slower (at least 0.5 seconds between requests, retry after 429/5xx). Optionally, the key as the environment variable `NCBI_API_KEY`. Set `NCBI_EMAIL` if you do not want to enter the e-mail in the terminal history. Returned records without an abstract are skipped. Writing `data/pubmed_pilot/papers.jsonl` is atomic; subsequent fetches append only new PMIDs. There are no automatic periodic fetches.

## Refresh existing publications

`fetch` appends new PMIDs. To re-check the stored publications, use
`refresh`, which fetches the same PMIDs without repeating the search:

```bash
python tools/splotdb_pubmed_ingest_v01.py refresh \
  --input data/pubmed_pilot/papers.jsonl \
  --output data/pubmed_pilot/papers_refreshed.jsonl --prepare-only
python tools/splotdb_pubmed_ingest_v01.py refresh \
  --input data/pubmed_pilot/papers.jsonl \
  --output data/pubmed_pilot/papers_refreshed.jsonl
python tools/splotdb_pubmed_ingest_v01.py index \
  --input data/pubmed_pilot/papers_refreshed.jsonl
```

Choose an output file that does not exist. The original is preserved, and a fetch
error does not publish a partial result. Records skipped by NCBI or
lacking an abstract keep their previous content and fetch time with the status
`NOT_RETURNED_RETAINED`. A text change sets `NOT_ANNOTATED` and
`source_refresh.annotations_require_review`; custom fields and the previous annotation
status remain stored. A subsequent refresh does not clear the need for review.
After manually verifying the text and labels, remove this marker or set it to `false`.
Check the summary and the file before further use. After indexing, restart
the Live Evidence server. The results show the fetch date and information
on whether an older version was retained after a failed refresh.

## 2. Generate embeddings and HNSW

```bash
python tools/splotdb_pubmed_ingest_v01.py index --prepare-only
python tools/splotdb_pubmed_ingest_v01.py index --batch-size 16
python tools/splotdb_pubmed_ingest_v01.py inspect
```

This step uses `sentence-transformers/all-MiniLM-L6-v2`, i.e. the same embedding model as SciFact. The separate database is stored as `runs/pubmed_pilot/splot.db`, collection `pubmed`. A rerun skips recomputing embeddings for identical text, updates changed metadata and rebuilds HNSW after text changes. If indexing is interrupted, run `index` again.

## 3. Run local Live Evidence on PubMed

Stop the previous server with `Ctrl+C` if it is still running. The new server uses port **8766** by default, so there is no conflict with the earlier `8765`.

```bash
python tools/splotdb_live_pubmed_v01.py --prepare-only
python tools/splotdb_live_pubmed_v01.py --serve --device mps
```

Open **http://127.0.0.1:8766** in the browser. Or a single query:

```bash
python tools/splotdb_live_pubmed_v01.py \
  --claim 'Mitochondrial dysfunction contributes to amyotrophic lateral sclerosis.' \
  --device mps
```

Pipeline: HNSW+BM25 -> RRF -> MedCPT -> top 5 -> detector on the abstract -> Stance on automatically selected sentences. The checkpoints are identical to those in SciFact: a separate detector and the *old* stance baseline (v0.3 did not demonstrate a generalising improvement). The original PubMed database is opened strictly read-only and copied to a temporary snapshot; the SplotDB module works on this copy, which is deleted on exit.

## Scope and limitations

- This is a **closed local pilot** of 100-500 abstracts. It is not a complete or real-time-updated PubMed. Fetching new publications requires deliberately running `fetch` + `index` + restarting Live Evidence.
- We do not present detector thresholds as scientific certainty; SUPPORT / REFUTE / INSUFFICIENT_EVIDENCE / UNCERTAIN are **unverified predictions**. We never change `NOT_ANNOTATED` to a negative label merely because an annotation is missing.
- The results are not suitable for clinical decisions or for being automatically written into the graph as facts.
- An abstract does not replace the full article. The metadata may not include all corrections and retractions; check the current status of the publication on PubMed.
- Do not redistribute abstracts in bulk without checking publishers' rights; bibliographic metadata and abstract text are not equivalent to a licence for redistribution.
- Do not run the local server behind a public proxy or tunnel. It does not require any permissions on the existing SciFact index.
- The experiment does not provide accuracy metrics for new claims without independent reference labels.

## Tests

The unit tests are offline and mock NCBI; they cover XML with sections, DOI, missing abstract, duplicates, retractions, data validation and a test of the new index on synthetic embeddings if the SplotDB package is available. The tests do not make real NCBI requests or run full model inference. They also cover refreshing, source preservation, protection of existing results and the need to review annotations after a text change.
