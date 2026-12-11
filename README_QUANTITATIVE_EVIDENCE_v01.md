# SplotDB Quantitative Evidence v0.1

Requires the installed Clinical Evidence v0.1 and v0.2 modules. Python standard library only. Does not modify the SQLite database, papers.jsonl or checkpoints. This adds an offline extraction/audit layer, not a new web interface.

Run from the project root:

```bash
python -m unittest discover -s tests -p 'test_splotdb_quantitative_evidence_v01.py' -v
python tools/splotdb_quantitative_evidence_v01.py --output runs/pubmed_quantitative_v01
```

Optional: append `--live-check` to run a fixed edaravone claim against the already running Clinical Evidence v0.2 server at 127.0.0.1:8768. Run in another terminal. Choose a new output directory if the previous one exists. If the server is absent, the request fails rather than silently treating it as a pass. No external API requests.

Outputs: `summary.json`, `numeric_mentions.jsonl` (matched source text, normalized section offsets, section SHA256, parsed values), `numeric_mentions.csv` (review table), optionally `live_query.json`. The source JSONL hash is recorded. The fixed regression examples are previously examined documents, not a held-out evaluation. PASS checks heuristic output against expectations, not biomedical truth. A missing retrieval is explicitly NOT_RETRIEVED. An unchanged original model prediction is not necessarily correct.

Patterns extract explicit p values with comparison operators, confidence intervals (source bounds preserved, reversal flagged), selected named effect estimates and sample-size mentions. No verified association of numbers with PICO, arms, endpoint, time window, or primary analysis. No automatic effect pooling, clinical conclusions, significance decisions, or inferred sample totals. Multiple outcomes and references to other trials may occur in the same abstract. Coverage is not recall. Numeric tokens not recognized by the patterns are omitted; absence is not evidence of absence. The live query check validates the v0.2 output format and displays reported flags; it does not repair the model.
