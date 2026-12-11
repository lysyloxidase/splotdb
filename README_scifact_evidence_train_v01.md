# SplotDB Evidence Verification v0.2 — SciFact 3-class fine-tuning

This experiment **does not modify the SplotDB database or existing benchmark files**. It only uses official SciFact training claim annotations and corpus abstracts. Results are written to a new `runs/scifact_evidence_train_*` folder.

## Dataset assumptions

- Gold `evidence[doc_id]` with `SUPPORT` -> `SUPPORT`.
- Gold `evidence[doc_id]` with `CONTRADICT` -> `REFUTE`.
- `cited_doc_ids` without any gold evidence for that cited abstract -> `INSUFFICIENT_EVIDENCE` (SciFact-specific no annotated abstract evidence, **not** global absence of scientific evidence).
- No random uncited papers are labeled neutral. Missing corpus articles are skipped; conflicting evidence labels per document are skipped.
- Each claim–abstract pair is represented once. Premise = the article's abstract, hypothesis = the claim.
- Data split is grouped by claim ID (80% training, 20% holdout); **the official `claims_dev.jsonl` is not used at all**, and neither is `claims_test.jsonl`.

## Installation and execution (macOS, existing `.venv`)

```bash
cd ~/Desktop/splotdb_project
unzip -o ~/Downloads/splotdb_evidence_train_v01.zip -d .
python -m unittest discover -s tests -p 'test_scifact_evidence_finetune.py' -v
python benchmarks/train_scifact_evidence_finetune.py --dry-run
python benchmarks/train_scifact_evidence_finetune.py --limit-claims 60 --epochs 1
python benchmarks/train_scifact_evidence_finetune.py --epochs 3 --batch-size 8 --max-length 256
```

The `--limit-claims 60` run is a short **technical check only**, not a meaningful benchmark. If your installed environment lacks dependencies:

```bash
python -m pip install torch transformers safetensors
```

The script loads the already-used `cross-encoder/nli-MiniLM2-L6-H768` classifier and **preserves its original three-output NLI head** (REFUTE=contradiction index 0; SUPPORT=entailment index 1; INSUFFICIENT=neutral index 2). It saves the best holdout checkpoint and a comparison against the unfine-tuned model on the same internal holdout. The model is not integrated into production SplotDB.

## Results

Inspect `runs/scifact_evidence_train_*/summary.json`, `holdout_baseline.csv`, `holdout_best.csv`, and the `best_model/` directory. Share `summary.json` from the full run for analysis. This is not an independent untouched benchmark: the holdout is used for selecting the best epoch, and SciFact dev has already been explored in earlier tests.
