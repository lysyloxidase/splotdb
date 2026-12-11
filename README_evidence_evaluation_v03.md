# SplotDB Evidence Evaluation v0.3

**Scope:** Re-score existing HealthVer TEST predictions with source-label provenance. This is **diagnostic**; HealthVer TEST has been examined repeatedly. No training, calibration, or SQLite mutation occurs. Requires only Python standard library.

## Install (from `~/Desktop/splotdb_project`)

```bash
unzip -o ~/Downloads/splotdb_evidence_evaluation_v03.zip -d .
python -m unittest discover -s tests -p 'test_evidence_evaluation_v03.py' -v
```

## 1. Validate the original datasets (no output writes)

```bash
python benchmarks/evaluate_evidence_v03.py \
  --per-pair runs/healthver_independent_20261122_171501/per_pair.csv \
  --provenance runs/healthver_provenance_audit_v01/pair_label_provenance.csv \
  --source-summary runs/healthver_provenance_audit_v01/summary.json \
  --prepare-only
```

Both provenance CSV rows **and** the source summary must confirm verification against the original tarball. Unverified or mismatched source data are rejected without silently repairing the records.

## 2. Re-score old and v0.3 with evidence-status separation

```bash
python benchmarks/evaluate_evidence_v03.py \
  --per-pair runs/healthver_independent_20261122_171501/per_pair.csv \
  --provenance runs/healthver_provenance_audit_v01/pair_label_provenance.csv \
  --source-summary runs/healthver_provenance_audit_v01/summary.json \
  --output runs/evidence_evaluation_v03
```

Generated files:

- `runs/evidence_evaluation_v03/summary.json`: official MultiVerS protocol results, explicitly annotated SUPPORT/REFUTE subset, cited-without-evidence-annotation subset. These are reported **separately**.
- `runs/evidence_evaluation_v03/REPORT.md`: readable comparison with data caveats.
- `runs/evidence_evaluation_v03/per_pair_epistemic.csv`: keeps `official_benchmark_label` and `semantic_reference_label` separate; for cited without rationale, semantic reference is **`NOT_ANNOTATED`**, never fabricated as `INSUFFICIENT_EVIDENCE`.
- `runs/evidence_evaluation_v03/manual_review_queue.csv`: false REFUTE->SUPPORT against explicit gold, missed explicit evidence, and **unannotated model predictions clearly marked as NOT errors**.

Expected input counts from existing verified HealthVer audit: 903 total pairs, 599 explicit SUPPORT/REFUTE, 304 cited without rationale annotation. Model scores are *uncalibrated*.

## 3. Optional: attach your 120 same-AI reviews (NOT gold)

If you generated `runs/healthver_blind_audit_v02/case_map_PRIVATE.csv` using the earlier blind-sample builder, and unpacked the two AI reviews to `runs/healthver_ai_review_120`, re-run the second command above with:

```bash
  --case-map runs/healthver_blind_audit_v02/case_map_PRIVATE.csv \
  --ai-review runs/healthver_ai_review_120/paired_AI_reviews_120.csv
```

This creates `same_model_AI_diagnostics_NOT_GOLD.csv`. The two AI passes never replace original annotations, never enter accuracy metrics, and **are not independent expert judgments**.

If the mapping file is unavailable, **skip step 3**. The core analysis works without it. Never join case IDs to publications by text similarity or order.

## Terminology / safeguards

- **Original benchmark operational `INSUFFICIENT_EVIDENCE`** for a cited document without annotated rationale remains in the *official benchmark protocol* only. This is the published dataset construction, not a proof of no biological evidence.
- **Reference `NOT_ANNOTATED`** is a data annotation status, not a model label; that subset is excluded from semantic accuracy and false-positive counts.
- **Predicted `INSUFFICIENT_EVIDENCE`** means the model judges this abstract insufficient; it is distinct from missing annotations.
- **Predicted `UNCERTAIN`** means abstention; it is distinct from both above.
- For the 599 explicitly annotated SUPPORT/REFUTE rows, predictions of insufficient evidence or uncertain are counted as incorrect under full three-class evaluation; conditional binary-stance accuracy is reported separately at its own coverage.
- Precision SUPPORT on the explicitly positive subset cannot be generalized to all 903 documents or real-world deployment. No threshold or checkpoint selection on the already-inspected test set.

The script does not download models, retrain anything, read the actual SQLite DB, or update any existing files in-place.
