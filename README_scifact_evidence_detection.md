# SplotDB Evidence Detection v0.1 — research-only

## Goal

An independent binary detector recognizes whether the **cited SciFact abstract** has an evidence annotation (`ANNOTATED_EVIDENCE`) or not (`NO_ANNOTATED_EVIDENCE`). A second script combines the detector with the **existing** `SUPPORT`/`REFUTE` classification checkpoint and compares the two-stage prediction with the previous three-class one.

**This is not full fact-checking or classification of scientific truth.** No annotation in the cited abstract ≠ no evidence in science. The evaluation data provide claim–document pairs up front; SplotDB HNSW/BM25 and MedCPT are not run here. The predicted probabilities are not calibrated.

## Required local files

- `data/scifact_official/data/claims_train.jsonl`
- `data/scifact_official/data/claims_dev.jsonl` (optional, for later exploration)
- `data/scifact_official/data/corpus.jsonl`
- `runs/scifact_evidence_train_20261114_185020/best_model/` (the previous stance model)

Requires the `torch` and `transformers` packages, which were already used in previous experiments. The ZIP contains only scripts; it does not contain model weights or SciFact data.

## 1. Unpack the ZIP into the project

```
cd ~/Desktop/splotdb_project
unzip -o ~/Downloads/splotdb_evidence_detection_v01.zip -d .
```

Contents: `benchmarks/scifact_detection_common.py`, `benchmarks/train_scifact_evidence_detector.py`, `benchmarks/evaluate_scifact_two_stage.py`, `tests/test_scifact_detection.py`.

## 2. Run the tests and the data audit without a GPU

```
python -m unittest discover -s tests -p test_scifact_detection.py -v
python benchmarks/train_scifact_evidence_detector.py --dry-run
```

For the full set you should get approx. 809 claims and approx. 919 known pairs (differences only if the local set was modified). Training will be split into 80/20 claim groups with `seed=42`, `val_fraction=0.2` — the same as the earlier stance training. Examples of a single claim are never split between train and holdout.

## 3. Initial smoke test (optional)

```
python benchmarks/train_scifact_evidence_detector.py --limit-claims 100 --epochs 1 --batch-size 8 --max-length 256 --device mps
```

This creates a separate folder. Do not use such a small model to assess quality. If some label is missing in the random split, use more claims.

## 4. Full detector training

```
python benchmarks/train_scifact_evidence_detector.py --epochs 3 --batch-size 8 --max-length 256 --seed 42 --device mps
```

In the console you will see `BASELINE`, followed by measurements after each epoch. The model with the highest Macro-F1 on the internal holdout will be saved. Saved files (locally):

- `runs/scifact_detection_train_YYYYMMDD_HHMMSS/best_model/` (weights and tokenizer)
- `summary.json`, `split.json`, `holdout_baseline.csv`, `holdout_best.csv`

**Method:** we use the existing three-output NLI head (contradiction/entailment/neutral) and train it *only* for binary recognition: `P(EVIDENCE) = P(contradiction) + P(entailment)`. This avoids random reinitialization of the head. Do not interpret the first two outputs of this detector as the evidence direction after training; the direction is determined by a separate stance checkpoint.

## 5. Comparing the 3-class vs 2-stage pipeline

Copy the exact folder from the `FINISHED: runs/scifact_detection_train_...` line and use it as `--run-dir`:

```
python benchmarks/evaluate_scifact_two_stage.py \
  --run-dir runs/scifact_detection_train_DATE_HERE \
  --split holdout \
  --device mps --batch-size 8 --max-length 256 \
  --stance-model runs/scifact_evidence_train_20261114_185020/best_model
```

Results are in `runs/scifact_two_stage_holdout_.../summary.json` and `per_pair.csv`. We test a fixed detector threshold of `0.5`, without searching for the best threshold on the holdout. The comparison is done on the same known pairs.

An optional **additional exploratory evaluation** on the official `dev` split (it has already been analyzed many times; it is not a fresh blind test):

```
python benchmarks/evaluate_scifact_two_stage.py \
  --run-dir runs/scifact_detection_train_DATE_HERE \
  --split dev --device mps
```

## Important limitations

1. The earlier stance model was already selected on **the same internal holdout** (seed=42). The two-stage evaluation on this set is a development experiment, not independent confirmation. The detector checkpoint is also selected on the holdout.
2. The separate detector does not see the true label at prediction time; the binary output decides whether to admit the stance output, and gold examples are not passed through up front.
3. `NO_ANNOTATED_EVIDENCE` means *a cited document without annotation* — it does not rule out evidence in the full text/another article.
4. The next stage, only if the results are convincing, is a comparison on a held-out set outside the current experiment cycle, and later actual integration with Hybrid → MedCPT → Evidence Sentence Selection → Evidence Detection → Stance retrieval.
5. This code changes nothing in SQLite and does not send clinical data.

## What to send for analysis

Paste into the conversation the `FINISHED` lines from training and the `DETECTOR`, `STANCE-ONLY`, `TWO-STAGE` lines from evaluation, ideally together with `summary.json`.
