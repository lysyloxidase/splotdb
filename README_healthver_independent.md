# SplotDB Independent Evaluation v0.1 — HealthVer

**Task:** Frozen external **claim + given abstract** verification, comparing old SciFact stance with Stance v0.3. Uses original old model to select top-3 sentences identically for both classifiers, existing evidence detector on full abstract, and the same score gate (0.50). Optional 0.80 abstention is precommitted; no threshold/model changes based on HealthVer test labels.

**Not end-to-end:** PubMed retrieval, RRF, MedCPT and SplotDB SQLite are NOT tested. Never describe this as external end-to-end retrieval validation. Source is [dwadden/healthver_entailment](https://huggingface.co/datasets/dwadden/healthver_entailment) by MultiVerS authors, which specifies the direct public dataset archive `https://scifact.s3.us-west-2.amazonaws.com/longchecker/latest/data.tar.gz`. We read `data/healthver/{claims_test,corpus}.jsonl` directly from its tarball, without executing third-party Python. The source card reports 903 known claim/abstract test pairs. If data archive changes, the exact SHA256 is recorded.

## Install and test (Mac, existing .venv)

```
cd ~/Desktop/splotdb_project
unzip -o ~/Downloads/splotdb_independent_healthver_v01.zip -d .
python -m unittest discover -s tests -p 'test_healthver_independent.py' -v
```

## Fetch and check inputs (no model loaded and no metrics)

```
python benchmarks/benchmark_healthver_independent.py --prepare-only
```

The only remote request downloads a public data archive. If download fails, obtain `data.tar.gz` from the documented URL and place it at `data/healthver_independent/data.tar.gz`, or pass `--archive PATH`.

## Run frozen test ONCE, without tuning based on test data

```
python benchmarks/benchmark_healthver_independent.py \
  --old-model runs/scifact_evidence_train_20261114_185020/best_model \
  --new-model runs/scifact_stance_v03_20261122_163901/best_model \
  --detector runs/scifact_detection_train_20261114_220614/best_model \
  --device mps \
  --batch-size 8 \
  --max-length 256 \
  --sentences 3 \
  --evidence-gate 0.5 \
  --confidence 0.8
```

Produces `runs/healthver_independent_.../summary.json` and `per_pair.csv`. Report accuracy, macro-F1, precision SUPPORT, REFUTE recall, REFUTE-as-SUPPORT, coverage, and paired McNemar test. The `new_selected_uncertain` variant counts abstention as wrong for all-pair metrics, and reports coverage separately. Do not compare accuracy on accepted cases with total baseline accuracy.

**Interpretation:** Only if v0.3 improves generalization on HealthVer test without an unacceptable increase in false SUPPORT does it merit promotion to candidate. This is a one-time external test, NOT a threshold development set. HealthVer is primarily COVID/public-health; independent from SciFact claim set but overlapping biomedical literature not exhaustively excluded. A separate newly curated, manually verified independent full retrieval test remains necessary. License: HealthVer CC BY-NC 2.0; research/non-commercial restrictions apply.

**Source:** https://huggingface.co/datasets/dwadden/healthver_entailment/blob/main/healthver_entailment.py (archive path + parsing logic)
