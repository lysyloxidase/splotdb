# SplotDB Evidence View v0.1 — evidence presentation

This is a **local audit preview** of 903 HealthVer pairs from the v0.3 evaluation. It does not change the SQLite database, does not train models and does not require a server or new Python libraries. It is not yet an integration with the production UI or the SplotDB schema.

## Installation in `~/Desktop/splotdb_project`

```bash
unzip -o ~/Downloads/splotdb_evidence_view_v01.zip -d .
python -m unittest discover -s tests -p 'test_evidence_view_v01.py' -v
```

## Generation

```bash
python tools/build_evidence_view_v01.py \
  --input runs/evidence_evaluation_v03/per_pair_epistemic.csv \
  --output runs/evidence_view_v01
open runs/evidence_view_v01/evidence_view.html
```

Outputs: `evidence_view.html` (a self-contained offline file, filtering, full abstracts), `evidence_records.jsonl` (structured, explicitly distinguished metadata) and `summary.json` (counts, SHA-256 of the source CSV). There is no data downloading and there are no network connections.

## Inviolable semantic rules

1. `official_benchmark_label=INSUFFICIENT_EVIDENCE` on a cited publication without an annotation is an **operational benchmark label**; `semantic_reference_label=NOT_ANNOTATED` means there is no known reference truth for this pair.
2. `predictions.*=INSUFFICIENT_EVIDENCE` is a **model prediction**; it does not automatically mean an absence of evidence in reality.
3. `predictions.*=UNCERTAIN` means **withholding a decision**, not an absence of evidence.
4. `EXPLICIT_EVIDENCE` refers to the **HealthVer annotation**, not to independently checked biological truth.
5. `detector_score` remains an uncalibrated diagnostic score; it is **not** a probability of correctness.
6. `evidence_records.jsonl` is an **audit export**. It should not be automatically imported into the evidence graph as confirmed facts.
7. HealthVer `test` has been analysed many times, so this preview **is not a new independent test**.

For large datasets the HTML file may be many MB. It contains the full abstract texts from the CSV and should be stored locally.
