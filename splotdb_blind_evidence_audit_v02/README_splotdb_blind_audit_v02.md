# SplotDB Blind Evidence Audit v0.2

## Purpose

The old and v0.3 SplotDB models have been repeatedly compared on SciFact and HealthVer TEST. Stop tweaking thresholds or training on this inspected test data. This package prepares an independently reviewed **diagnostic** label audit. It is not a fresh independent generalization benchmark; HealthVer TEST was already inspected.

## Step 1 — Install and build blind reviewer pack

Run in `~/Desktop/splotdb_project`:

```bash
unzip -o ~/Downloads/splotdb_blind_evidence_audit_v02.zip -d .
python -m unittest discover -s tests -p 'test_healthver_blind_audit_v02.py' -v
python benchmarks/build_healthver_blind_audit_v02.py \
  --per-pair runs/healthver_independent_20261122_171501/per_pair.csv \
  --provenance runs/healthver_provenance_audit_v01/pair_label_provenance.csv \
  --output runs/healthver_blind_audit_v02
open runs/healthver_blind_audit_v02/reviewer.html
```

The builder requires all source labels to match a provenance file marked VERIFIED against the original dataset tarball. It uses deterministic seed 20261122, **40 pairs per source label stratum (SUPPORT, REFUTE, citation without explicit annotation)** and at most **one pair per distinct claim** (120 cases total). This is not an unbiased estimate of the full HealthVer distribution; report results by strata or only as diagnostic comparison. It is a *new sample from the same already-inspected test set*, not an untouched test.

## Step 2 — Two blind independent reviewers

Share **only** `reviewer.html` with the reviewers, not the `case_map_PRIVATE.csv`, `manifest_PRIVATE.json`, `pair_label_provenance.csv`, previous AI reviews, or model outputs. `reviewer.html` contains only opaque case IDs, claims, titles and full abstracts. It is a self-contained offline HTML with local browser storage and CSV export. Two reviewers may use different machines, or enter reviewer IDs `R1` / `R2` with independent local storage. Reviewers should not consult each other or earlier predictions while assigning initial labels.

Required categories: `SUPPORT`, `REFUTE`, `INSUFFICIENT_EVIDENCE`, `UNDETERMINABLE`. For SUPPORT/REFUTE demand a direct, quotable abstract span and short rationale. For insufficient evidence, note why the abstract does not resolve the WHOLE claim. Do not confuse an evidence-free citation with a proven NEI example.

Save each CSV as `~/Downloads/splotdb_blind_R1.csv` and `~/Downloads/splotdb_blind_R2.csv`. If only one reviewer is available, the package can store their assessment, but **must not** be reported as independent consensus validation.

## Step 3 — Compare reviews without benchmark labels

```bash
python benchmarks/summarize_healthver_blind_audit_v02.py \
  --run-dir runs/healthver_blind_audit_v02 \
  --reviewer1 ~/Downloads/splotdb_blind_R1.csv \
  --reviewer2 ~/Downloads/splotdb_blind_R2.csv
```

Produces `reviewer_agreement.csv`, `agreement_summary.json`, and `adjudication_template.csv`. Cohen's kappa is descriptive; cases are sampled by claim and stratum, not as a natural dataset distribution. `adjudication_template.csv` includes disputed cases and both assessments but NEVER HealthVer gold or SplotDB predictions.

## Step 4 — Adjudicate differences; ONLY THEN reveal gold/model predictions

A third reviewer or reconciliation process fills `final_label` for all disagreement rows in `adjudication_template.csv`, saved as `adjudication_filled.csv`.

```bash
python benchmarks/summarize_healthver_blind_audit_v02.py \
  --run-dir runs/healthver_blind_audit_v02 \
  --reviewer1 ~/Downloads/splotdb_blind_R1.csv \
  --reviewer2 ~/Downloads/splotdb_blind_R2.csv \
  --adjudication ~/Downloads/adjudication_filled.csv \
  --reveal
```

This produces `post_adjudication_scores_PRIVATE.json` and `scored_post_adjudication_PRIVATE.csv`. The script fails if both reviewers did not finish or any disagreement is not adjudicated. It reports SplotDB old/v0.3 scores vs independent ABSTRACT-level assessment, plus upstream benchmark-vs-assessment agreement. `UNDETERMINABLE` is excluded from quantitative scores but counted. No training or threshold calibration on this previously inspected HealthVer TEST set.

## After diagnostic

If many explicit HealthVer labels fail independent abstract-only adjudication, stop claiming detector misses are established false negatives; describe label/abstraction mismatch. If explicit labels are well-supported by abstract, quantify detector domain shift and **plan new detector training using separate training data**. Reserve an untouched future corpus or independently annotated prospective set for final validation. Keep current checkpoints frozen.
