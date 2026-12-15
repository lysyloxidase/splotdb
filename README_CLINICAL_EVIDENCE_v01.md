# SplotDB Clinical Evidence v0.1

A local, **unvalidated** enrichment of PubMed results with the publication type and interpretation limitations. It uses the `publication_types` metadata already stored by the v0.1 importer. If detailed metadata are missing, it applies simple rules on the title/abstract, marked `TITLE_ABSTRACT_HEURISTIC`. This is not a GRADE assessment, a risk-of-bias assessment, validation of a clinical outcome, or a ruling on the truth of a claim.

## 1. Installation

```bash
cd ~/Desktop/splotdb_project
unzip -o ~/Downloads/splotdb_clinical_evidence_v01.zip -d .
python -m unittest discover -s tests -p 'test_splotdb_clinical_evidence_v01.py' -v
```

## 2. Metadata audit of the whole local corpus — without models

```bash
python tools/splotdb_clinical_evidence_v01.py \
  --papers data/pubmed_pilot/papers.jsonl \
  --output runs/pubmed_clinical_audit_v01
```

Check `runs/pubmed_clinical_audit_v01/summary.json` and `publication_designs.csv`. If the directory exists, use a new output name instead of overwriting the results.

## 3. Local version of Live Evidence with publication type

```bash
python tools/splotdb_live_clinical_v01.py --prepare-only
python tools/splotdb_live_clinical_v01.py --serve --device mps
```

Open **http://127.0.0.1:8767**. Leave the existing `8766` interface unchanged. Or run a single query from the terminal:

```bash
python tools/splotdb_live_clinical_v01.py \
  --claim 'Restoring mitochondrial function has been proven to cure amyotrophic lateral sclerosis in humans.' \
  --device mps
```

## What is added to the response?

For each document: `clinical_evidence.design`, `design_basis`, `publication_types_source`, `flags`, `claim_scope`, `clinical_effect_status=NOT_ASSESSED`. The reference state is invariably `NOT_ANNOTATED`; old model predictions are not overwritten. The SQLite source is opened by the existing Live PubMed as a temporary snapshot. We do not modify the index or the models.

**Limitations:** categories derived from the text are heuristics. The `Review` type does not prove the quality of the review or the independence of the cited studies. The `Clinical Trial` type does not guarantee proper randomisation, absence of bias, significance of the result, or a cure. The mere appearance of the word `cure` is not evidence. Clinical assessments require explicit endpoints, a group comparison, the population, the methodology and a check of the source/full-text. Results may become outdated after a publication is retracted/corrected.

**Security:** the API runs locally on `127.0.0.1`. Do not expose the server publicly; do not use the predictions for clinical decisions. It contains the same uncalibrated checkpoint as the earlier pilot. Passing unit tests does not mean the whole inference has been checked on a Mac.
