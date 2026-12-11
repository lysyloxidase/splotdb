# SplotDB Evidence Verification v0.1 — first independent module

This package adds **one new experiment** and tests. It does not modify `splotdb/core.py`, any SQLite database, or existing benchmarks.

## Setup on Mac / VS Code

```bash
cd ~/Desktop/splotdb_project
unzip -o ~/Downloads/splotdb_evidence_verification_v01.zip -d .
python -m pip install 'transformers' torch
python -m unittest discover -s tests -p test_scifact_evidence.py -v
python benchmarks/benchmark_scifact_evidence.py --limit-claims 15 --prepare-only
python benchmarks/benchmark_scifact_evidence.py --limit-claims 15
python benchmarks/benchmark_scifact_evidence.py
```

The official SciFact dataset is expected at `data/scifact_official/data/corpus.jsonl` and `claims_dev.jsonl`.

If the Apple MPS device fails, try the last command with `--device cpu`. The first real model run downloads `cross-encoder/nli-MiniLM2-L6-H768` from Hugging Face.

## What is being tested

* `abstract`: Given a **known claim–document pair**, use the entire abstract as NLI premise. Annotated evidence documents become SUPPORT / REFUTE. Only **cited documents without evidence annotations** are treated as provisional INSUFFICIENT_EVIDENCE (not all unannotated papers!).
* `rationale`: Given **gold evidence sentences**, predict SUPPORT / REFUTE. This is an oracle setting; it cannot be used as evidence that SplotDB automatically extracts rationale sentences.
* Predictions from a general-purpose NLI model are **not scientifically verified facts**. No graph edges are created in this experiment.
* This is not an end-to-end retrieval evaluation and does not test evidence sentence selection.
* SciFact `dev` has already been discussed in the broader project. Treat results as exploratory; use untouched data for final evaluation. Do not use test annotations to tune the system.

## Output

In a new `runs/scifact_verification_<timestamp>/` folder:

* `abstract_predictions.csv` – predictions and uncalibrated model scores for cited documents
* `rationale_predictions.csv` – predictions based on gold excerpts
* `summary.json` – counts, accuracy, per-class F1, confusion matrix, warnings
* `*_pairs.csv` – pair IDs, labels, provenance; texts omitted from exported CSV for size

The user can send `summary.json` and a few mistaken predictions to analyze failure modes.

## Technical details

Model labels: contradiction -> REFUTE, entailment -> SUPPORT, neutral -> INSUFFICIENT_EVIDENCE. Pair order is **premise=document**, **hypothesis=claim**. Gold labels are read from SciFact official `evidence` annotations, which differ from BEIR qrels.

The pairwise benchmark is an intermediate research baseline for biomedical evidence verification, **not** a medical decision support system.
