# SplotDB — Evidence Sentence Selection v0.1 (diagnostic)

This experiment uses the **existing** SciFact data and **existing** fine-tuned MiniLM checkpoint. It makes no modifications to SQLite / SplotDB core or to trained model weights. The experiment scores individual abstract sentences with the NLI model, ranks them by `P(SUPPORT) + P(REFUTE)`, and evaluates sentence selection and downstream document stance after selecting top 1 or top 3. Rank score is **not calibrated truth confidence**.

## Setup

Run from the project root on macOS with the existing virtual environment:

```bash
cd ~/Desktop/splotdb_project
unzip -o ~/Downloads/splotdb_sentence_selection_v01.zip -d .
python -m unittest discover -s tests -p test_scifact_sentence_selection.py -v
python benchmarks/benchmark_scifact_sentence_selection.py --prepare-only --limit-claims 15
python benchmarks/benchmark_scifact_sentence_selection.py --limit-claims 15 --device mps
```

If all works, evaluate all 300 dev claims:

```bash
python benchmarks/benchmark_scifact_sentence_selection.py --limit-claims 0 --device mps
```

By default it uses:
- SciFact: `data/scifact_official/data/claims_dev.jsonl`, `corpus.jsonl`
- checkpoint: `runs/scifact_evidence_train_20261114_185020/best_model`
- token limit 256, batch size 8
- earlier `benchmarks/benchmark_scifact_evidence.py` module (must exist)
- torch, transformers (already installed in this project)

In a new `runs/scifact_sentence_selection_<timestamp>/` folder, inspect `summary.json`, `sentence_selection_audit.csv`, and per-condition predictions.

## What metrics mean

- `sentence_selection.hit_any_rationale_sentence` = fraction of **gold positive claim-document pairs** whose selected top-K intersects *any* annotated SciFact rationale group.
- `hit_complete_one_rationale_group` = fraction where *at least one whole annotated rationale group* fits within the selected K sentences; this is stricter for multi-sentence evidence.
- `full_abstract`, `top_1`, `top_3`: three-class accuracy and macro-F1 on the **same known claim-document pairs**, containing both positive annotation pairs and cited but unannotated abstract pairs.
- `conditional_stance_on_gold_positive_pairs`: SUPPORT-vs-REFUTE by comparing the model scores, **using known gold-positive status only for analysis**. Not an autonomous system.
- `gold_rationale_oracle`: labels assessed on the **first annotated rationale group of gold positive documents**, provided by dataset annotations; no NEI examples, not directly comparable with three-class macro-F1 of the other conditions.

## Limitations

This is **NOT end-to-end evidence retrieval**. Document IDs and gold-positive/cited pairs are supplied in advance by official SciFact. The reranker is not invoked. A model trained on entire abstracts is being applied to single sentences with distribution shift. Ranking by NLI evidence probability is a simple exploratory heuristic, not an independently trained sentence selector. The already-explored dev data must not be treated as a new held-out test. Do not interpret NLI scores as biomedical truth, clinical evidence, or graph edge validation. Avoid tuning thresholds on this dev set.
