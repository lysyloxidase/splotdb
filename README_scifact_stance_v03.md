# SplotDB — Evidence Stance v0.3

Two new research modules, without overwriting the code or results of previous experiments:

- `benchmarks/train_scifact_stance_v03.py` — trains SUPPORT/REFUTE only, on the **annotated evidence-sentence groups** of the official SciFact `claims_train.jsonl`; no neutral examples and no randomly selected articles.
- `benchmarks/evaluate_scifact_stance_e2e_v03.py` — reads the **existing** E2E Top-5 `per_doc.csv`; keeps the same documents, order, selected sentences and detector score; re-scores the selected fragments with the new model. It does not run retrieval and does not modify SplotDB SQLite.
- `benchmarks/scifact_stance_v03_common.py` — shared data-preparation and metrics logic.
- `tests/test_scifact_stance_v03.py` — 9 unit tests.

## 1. Installation in the existing project

```bash
cd ~/Desktop/splotdb_project
unzip -o ~/Downloads/splotdb_stance_v03.zip -d .
python -m unittest discover -s tests -p 'test_scifact_stance_v03.py' -v
python benchmarks/train_scifact_stance_v03.py --dry-run
```

Expected data:
`data/scifact_official/data/{claims_train.jsonl,claims_dev.jsonl,corpus.jsonl}`.

## 2. Local training on a Mac with MPS

```bash
python benchmarks/train_scifact_stance_v03.py \
  --epochs 3 --batch-size 8 --max-length 256 --device mps
```

A run creates `runs/scifact_stance_v03_YYYYMMDD_HHMMSS/` with:

- `best_model/` — checkpoint selected only by validation F1;
- `splits.json` — claim identifiers (train ~65%, validation ~15%, test ~20%);
- `summary.json` — loss, baseline and validation results, and the final one-time test on the internal holdout;
- `internal_test.csv` — cases where the evidence direction was wrong.

**Important:** the test on held-out examples is run **once**, after checkpoint selection is finished. The split is by claim ID, so fragments of the same claim do not mix between parts. This is still an internal test from the same SciFact distribution, not an independent external benchmark.

We do not use `claims_dev.jsonl` for training, epoch selection or thresholds. Training uses NLI MiniLM and keeps the original output order `contradiction=0, entailment=1, neutral=2`. The loss is computed only on the REFUTE/SUPPORT class logits; the model does not learn to detect absence of evidence here. For multi-sentence annotations, the evidence sentences go into a single example in the correct order.

## 3. Measure only the effect of the new classifier on the frozen Top-5

```bash
RUN_DIR="$(ls -dt runs/scifact_stance_v03_* | head -1)"

python benchmarks/evaluate_scifact_stance_e2e_v03.py \
  --per-doc runs/scifact_e2e_20261122_154716/per_doc.csv \
  --model "$RUN_DIR/best_model" \
  --device mps --batch-size 8 --max-length 256 \
  --confidence-threshold 0.80
```

Output in `runs/scifact_stance_e2e_v03_.../`:

- `summary.json`: the same metrics for `baseline`, `new_forced`, `new_abstain`;
- `per_doc.csv`: the new model's predictions and scores for **the same** publications and selected fragments.

Decisions:

- `baseline`: the previous `pred_two_stage` from the Top-5 file.
- `new_forced`: the previous detector (threshold 0.5) + the new two-class stance.
- `new_abstain`: the same pipeline, but if the detector indicates evidence and the highest conditional stance score is below **0.80**, the answer is `UNCERTAIN`.

The 0.80 threshold was set **in advance** in this package, not chosen based on SciFact `dev` metrics. Model scores are not a calibrated probability of truth. When the detector score is below 0.5, we return the operational label `INSUFFICIENT_EVIDENCE` — this does **not** mean global absence of scientific evidence.

The script reports SUPPORT precision only for annotated pairs; the remaining `UNJUDGED` records are not automatically negative. It also reports REFUTE recall, REFUTE→SUPPORT, the `UNCERTAIN` share, and success among claims with annotated evidence. Parameters should not be tuned on this repeatedly analyzed `dev` set.

## 4. Interpretation

After the experiment, compare above all the **number of REFUTE→SUPPORT**, REFUTE recall, SUPPORT precision on judged pairs, decision coverage, and the total number of correct evidence results among claims.

If the model is clearly worse, it should be rejected rather than having its thresholds tuned on `dev`. If the improvement is convincing, the next task is an *external benchmark with new annotations*, including a review of the `UNJUDGED` cases.

**Status:** the package passed unit tests and a data-preparation smoke test on synthetic examples. It does not include trained weights, and full training on your Mac was not run in the author's environment.
