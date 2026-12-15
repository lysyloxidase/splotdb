# SplotDB Reliability & Evidence Evaluation v0.1

Goal: to test how more cautious, **pre-specified** decision rules change the risk of a false SUPPORT and the share of withheld rulings. Without re-running models, training, changing the original results or writing to SQLite.

## Installation

```bash
cd ~/Desktop/splotdb_project
unzip -o ~/Downloads/splotdb_reliability_v01.zip -d .
python -m unittest discover -s tests -p 'test_scifact_reliability.py' -v
```

## Running on your Top-5 experiment

```bash
python benchmarks/scifact_reliability_audit.py \
  --per-doc runs/scifact_e2e_20261122_154716/per_doc.csv \
  --per-claim runs/scifact_e2e_20261122_154716/per_claim.csv
```

The script will write a new directory `runs/scifact_reliability_...` with:

- `summary.json` — results of all pre-defined policies.
- `risk_coverage.csv` — comparison of false-SUPPORT risk, coverage, REFUTE recall and the number of `UNCERTAIN`.
- `per_doc_policy_comparison.csv` — predictions for all 1500 pairs.
- `manual_review_queue.csv` — P0: REFUTE wrongly SUPPORT, P1: no annotated evidence wrongly SUPPORT, P2: unjudged publications with SUPPORT, P3: missed SUPPORT. The columns for manual annotation are empty.

## Definitions and limitations

`baseline`: the original behaviour of the system, without `UNCERTAIN`.

`cautious` and `strict`: two **heuristic**, previously fixed policies. Returning `UNCERTAIN` is an explicit abstention from a ruling; it is not a synonym for `INSUFFICIENT_EVIDENCE`. The conditions include a detector threshold and a SUPPORT/REFUTE relation condition, computed from both uncalibrated scores of the stance model.

**WARNING:** numbers expressed as p_* are not a verified probability of truth. Tightening a threshold may increase precision at the cost of recall and the number of withheld decisions. You must not pick the best thresholds based on the presented `dev` results and treat that as validation.

On SciFact `dev` there are no complete labels for most publications returned by the retriever. `UNJUDGED` is not a negative label. Results on annotated pairs are no guarantee of quality on the remaining pairs. The model classifies the relation between a claim and a specific abstract; it does not rule on the truth of the claim globally.

**Next steps:** manually assess (with the original abstracts) a representative, random sample of `UNJUDGED` publications, as well as all P0 errors. Then freeze the policy and carry out an independent evaluation on a previously unused dataset. Do not create verified graph relations without human verification.

## Ready-made results

The ZIP also contains reports created from your earlier Top-5 run: `reports/scifact_top5_reliability/`. This data can be analysed right away, without re-running the experiment on the Mac. On 280 judged pairs, the baseline/cautious/strict policies give 30/11/5 wrong SUPPORT respectively; at the same time, overall success on 188 claims drops 122/103/89. **You must not pick one of the policies based on these results as finally validated**.
