# SplotDB Evidence Query/API v0.1 — local prototype

**What it does:** you enter a new English-language biomedical claim. The engine runs real retrieval over the **already indexed 5183 SciFact abstracts**, MedCPT, a full-abstract detector, selection of 3 sentences and a SUPPORT/REFUTE classifier. In the browser you get 5 documents, source fragments, the SciFact identifier and clear uncertainty warnings. It also exposes local `POST /api/query` and `GET /api/health`.

**What it does not do:** it does not search current PubMed, does not download new publications, does not create verified facts, does not update a persistent graph, and does not replace a physician's or scientific assessment. It does not measure accuracy on new queries, because they have no annotations. The models come from earlier SciFact training; as a reference we use the **old** Stance checkpoint, since v0.3 did not show a generalizing advantage on HealthVer.

## Requirements

Run from `~/Desktop/splotdb_project` in the existing `.venv`, with the `torch`, `transformers` and `sentence-transformers` packages installed and the existing `splotdb` module. The project must contain:

- `benchmarks/benchmark_scifact_end_to_end.py` and `benchmarks/scifact_e2e_common.py` (from the previous end-to-end package),
- `runs/scifact_index/splot.db` (5183 records, HNSW up to date),
- `data/scifact_official/data/corpus.jsonl`,
- `runs/scifact_detection_train_20261114_220614/best_model`,
- `runs/scifact_evidence_train_20261114_185020/best_model`.

The script loads models from local directories or Hugging Face (the first use of a model may access the Internet). It does not expose SplotDB on a public network — the server binds only to `127.0.0.1` and does not configure CORS.

## Installation and tests

```bash
cd ~/Desktop/splotdb_project
unzip -o ~/Downloads/splotdb_live_evidence_v01.zip -d .
python -m unittest discover -s tests -p 'test_splotdb_live_evidence_v01.py' -v
python tools/splotdb_live_evidence_v01.py --prepare-only
```

## Option A: browser — recommended

```bash
python tools/splotdb_live_evidence_v01.py --serve --device mps
```

After starting, open **http://127.0.0.1:8765** in a browser. You can enter successive claims without reloading the models each time. Stop the server with `Ctrl+C`.

## Option B: single query in the terminal

```bash
python tools/splotdb_live_evidence_v01.py \
  --claim 'Vitamin D supplementation reduces respiratory infection risk.' \
  --device mps
```

The script saves the full JSON response to `runs/live_evidence_query_YYYYMMDD_HHMMSS.json`. Optionally `--output runs/my_query.json` or `--top-docs 3`.

## API semantic contract

`POST /api/query` with JSON: `{"claim":"Vitamin D supplementation reduces respiratory infection risk."}`. Result:

- `query` — the exact query,
- `results[].doc_id/title/abstract/selected_text/selected_sentence_ids` — the local publication and fragments,
- `results[].prediction` — the model prediction `SUPPORT`, `REFUTE`, `INSUFFICIENT_EVIDENCE` or `UNCERTAIN`, **not a confirmed fact**,
- `results[].historical_forced_prediction` — the historical decision with threshold .5, diagnostic only,
- `results[].reference_label=NOT_ANNOTATED` — we do not know the reference label for a new claim,
- `results[].evidence_score_uncalibrated` and `stance_scores_uncalibrated` — model scores, **not calibrated scientific reliability**,
- `claim_truth_status=NOT_ESTABLISHED` — the system does not assign a global truth status to the claim.

The detector threshold .5 is a historical configuration, not a safety threshold. The additional `UNCERTAIN` rule (when NLI ranks neutral as the strongest class) is an experimental heuristic, not a validated way of reducing risk. SplotDB is not ready for clinical use.

## Data protection

The original SQLite is opened read-only and then copied with `sqlite3.backup` to a temporary directory. The `SplotDB` object operates **only on this copy** (its constructor may perform schema modifications). When finished, the copy is deleted. The server uses the Python standard library, binds to `127.0.0.1`, verifies the JSON type and size, limits the query text and rejects mismatched `Origin`. This version has no write endpoint, graph export or authentication. **Do not expose this server through a tunnel or reverse proxy.**

## Test limitations

Unit tests check query handling, response structure, decision logic and execution on an artificial mock. **The full pipeline was not run on your Mac or on the checkpoints**, which remain local on your machine. If an error or MPS out-of-memory occurs, show the whole stack trace; do not automatically raise the GPU memory limit.
