# SplotDB HealthVer Gold Provenance Audit v0.1

This experiment **does not train models, does not tune a threshold and does not replace the original benchmark labels**. It verifies the provenance of 903 labels from HealthVer/MultiVerS and shows diagnostics separately for 599 documents with an explicit SUPPORT/REFUTE annotation and 304 cited documents without an annotation (in the source benchmark: NEI).

Protocol sources:
- [Official HF builder — HealthVer/MultiVerS](https://huggingface.co/datasets/dwadden/healthver_entailment/blob/main/healthver_entailment.py), `verdict = "NEI"` when there is no `evidence` for the cited document.
- [MultiVerS (Wadden et al., NAACL 2022)](https://aclanthology.org/2022.findings-naacl.6/).
- [HealthVer (Sarrouti et al., EMNLP 2021)](https://aclanthology.org/2021.findings-emnlp.297/).

The result of the previous test is a **correct result with respect to the original benchmark protocol**. At the same time, `CITED_NO_EVIDENCE_ANNOTATION` should be stored as a provenance attribute and not interpreted as an independently verified absence of evidence in the world. The collected opinions of a single AI reviewer do not replace the original gold or an expert assessment.

## Installation (Mac, existing project)

```bash
cd ~/Desktop/splotdb_project
unzip -o ~/Downloads/splotdb_healthver_provenance_v01.zip -d .
python -m unittest discover -s tests -p 'test_healthver_provenance_audit.py' -v
```

## Source + results audit (no new predictions)

```bash
python benchmarks/healthver_provenance_audit.py \
  --per-pair runs/healthver_independent_20261122_171501/per_pair.csv \
  --archive data/healthver_independent/data.tar.gz \
  --review data/healthver_manual_labels_reviewer_AI.csv \
  --output runs/healthver_provenance_audit_v01
```

This script reads `claims_test.jsonl` **directly from the tarball**, identifies the source of the labels, and then compares all pair identifiers and labels with the stored predictions. If the given tarball path does not exist, the script sets `source_verification=NO_INFERRED_FROM_BENCHMARK_PARSER` and prints a warning; such a result is not equivalent to independent verification. When the `data.tar.gz` file is missing, you can re-run the earlier `python benchmarks/benchmark_healthver_independent.py --prepare-only` (data download, without model inference).

Outputs:
- `summary.json`: three separate evaluation groups (903, 599, 304) and bootstrap intervals computed over *claims*, not over pairs.
- `pair_label_provenance.csv`: the original label, its source, the result of verification against upstream, and the model predictions.
- `manual_adjudication_queue.csv`: 60 preliminary, **non-expert** AI assessments, kept alongside, not instead of, the original label.

## Interpretation

1. **903 pairs:** reproduces the original MultiVerS/HealthVer benchmark; NEI is the official operational label for a cited document without an explicit annotation.
2. **599 pairs with explicitly marked evidence:** allows assessing how often the detector rejects evidence marked in the source and how the model distinguishes SUPPORT from REFUTE. Computing Accuracy on this group still penalises an `NEI` prediction, because the source considers these documents to be evidence.
3. **304 pairs with cited, unmarked documents:** keep the original NEI label in the benchmark, but their actual evidential sufficiency requires checking. Do not treat SUPPORT predictions as proven medical errors.
4. **Sample of 60:** non-representative, deliberately selected for diagnostics. It requires a second independent reviewer and access to the original source passages.

**Note:** HealthVer `test` and its labels have already been analysed many times. Do not train or optimise thresholds on this set, and do not present another test on it as a new independent validation.
