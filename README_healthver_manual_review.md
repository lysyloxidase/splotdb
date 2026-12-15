# SplotDB — manual HealthVer evidence adjudication v0.1

Objective: blindly evaluate the evidential sufficiency of **60 targeted HealthVer claim–abstract pairs** from the previous diagnostic. Each record includes a complete abstract and claim. This is a **deliberately error-stratified** sample (15 of each: missed REFUTE, missed SUPPORT, REFUTE→SUPPORT, and insufficient-evidence→SUPPORT). It is NOT a random test sample, and rates obtained on it must not be extrapolated to all HealthVer test pairs.

## Quick start (macOS, from splotdb_project)

```bash
unzip -o ~/Downloads/splotdb_healthver_manual_v01.zip -d .
python -m unittest discover -s tests -p 'test_healthver_manual_review.py' -v
open tools/healthver_manual_review_60.html
```

The HTML is standalone, works offline, uses no Python packages, and does **not** send data anywhere. It saves locally in browser localStorage, if enabled. Use its CSV export button periodically (the locally built page currently has Polish button labels; the exported CSV columns are what the summarizer reads). Review all 60 cases and export the file at the end. The first view deliberately **hides** the HealthVer gold annotation, model predictions and the selected passage to minimize anchoring. These are revealed only after saving the initial review. Cases are in a fixed shuffled order.

Evaluate only the relation between **the quoted claim and the complete abstract**, not whether the medical claim is true in the world. `INSUFFICIENT_EVIDENCE` means this abstract does not contain sufficient direct evidence; `UNDETERMINABLE` means you cannot responsibly adjudicate the text. In particular, mere mention of the topic or co-occurrence does not suffice for SUPPORT or REFUTE. Assess whether purported evidence is direct and contextually adequate. When doubtful, explain briefly in the notes.

For independence, a second reviewer should annotate at least the disputed cases without seeing the first reviewer's decisions. Adjudicate disagreements with references to the original papers. If the user is not a domain expert, treat this as preliminary triage, not an expert adjudication.

## Summarize the exported CSV

```bash
python benchmarks/summarize_healthver_manual_review.py \
  --annotations ~/Downloads/healthver_manual_labels_reviewer1.csv \
  --source data/healthver_manual_review_60.csv
```

Results: `runs/healthver_manual_review_YYYYMMDD_HHMMSS/summary.json` and `review_joined.csv`. Partial reviews are allowed: the report shows number completed and excludes incomplete labels from concordance. **No fitting, no thresholds, no checkpoint modification, no retriever/database writes.**

## Interpretation

1. If many `GATE_MISSED_REFUTE` / `GATE_MISSED_SUPPORT` cases are judged `INSUFFICIENT_EVIDENCE`, diagnose benchmark annotation or evidential relevance before retraining. This does NOT establish that all 344 cases are mislabeled.
2. If most examined gate errors contain direct labeled evidence, investigate domain shift and detector false negatives. Develop detector v0.2 only using *separate training/validation data*.
3. Never fit thresholds using these HealthVer **test** records and then claim another evaluation on the same test is independent.
4. Review groups are 15 pairs each; several pairs share claims or papers. Do not report confidence intervals as if observations were independent or representative.
5. The only purpose of this stage is error characterization and prioritizing the next research experiment. Previous Top-5 checkpoints remain unchanged.
