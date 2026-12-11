# SplotDB Clinical Evidence v0.2 — read-only analysis of study methods and outcomes

This update runs on the **existing** 327-record (or larger) PubMed pilot corpus and the existing SciFact detector/stance checkpoints. It **does not** retrain models, change historical predictions, label biomedical truth, or alter any existing SQLite database.

## Install on Mac (from SplotDB project root)

```bash
cd ~/Desktop/splotdb_project
unzip -o ~/Downloads/splotdb_clinical_evidence_v02.zip -d .
python -m unittest discover -s tests -p 'test_splotdb_clinical_evidence_v02.py' -v
```

Requires the existing SplotDB v0.1 PubMed and Clinical Evidence files, plus their previously installed Python packages:
`tools/splotdb_pubmed_ingest_v01.py`, `tools/splotdb_live_pubmed_v01.py`, `tools/splotdb_clinical_evidence_v01.py`, and the `benchmarks/` scripts.

## 1. Offline audit of all existing publications (no GPU, no internet)

```bash
python tools/splotdb_clinical_evidence_v02.py \
  --papers data/pubmed_pilot/papers.jsonl \
  --output runs/pubmed_clinical_audit_v03
```

Outputs:
- `runs/pubmed_clinical_audit_v03/summary.json`
- `runs/pubmed_clinical_audit_v03/design_outcome_audit.csv`

The script **refuses to overwrite** an existing output directory. Use a new `--output` path if it already exists. The source `papers.jsonl` is read-only.

## 2. Launch the new local browser interface

Stop the previous server on port 8767 with `Ctrl+C` before loading another full set of models on the Mac. Verify the indexed DB exists:

```bash
python tools/splotdb_pubmed_ingest_v01.py inspect
python tools/splotdb_live_clinical_v02.py --prepare-only
python tools/splotdb_live_clinical_v02.py --serve --device mps
```

Open **http://127.0.0.1:8768** and enter:

`Edaravone slows functional decline in patients with amyotrophic lateral sclerosis.`

CLI option (also saves a timestamped JSON report):

```bash
python tools/splotdb_live_clinical_v02.py \
  --claim 'Edaravone slows functional decline in patients with amyotrophic lateral sclerosis.' \
  --device mps
```

## What the update does

1. Resolves explicit trial-design conflicts: **PMID 35006266** explicitly describes a matched **cohort study**, not a newly randomized trial. PubMed metadata can still tag it as an RCT; both the original metadata and the detected conflict remain visible.
2. Detects **post-hoc/secondary analysis** even when the PubMed record carries RCT metadata (e.g. PMIDs **41653003**, **41653008**, **33109706**). Recognizes explicit Study 19 / MCI186-19 / NCT01492686 mentions and reports possible shared source datasets, without treating mention alone as proof of duplicated participants.
3. Extracts **qualitative** endpoint-result statements from the study abstract, prioritizing CONCLUSION / INTERPRETATION ahead of RESULTS and excluding BACKGROUND to avoid attributing another trial's result to the current paper.
4. Flags a possible discrepancy between `SUPPORT` / `REFUTE` and a matched abstract statement. For **PMID 35006266**, a SUPPORT prediction with a negative cohort conclusion triggers `POSSIBLE_MODEL_SUPPORT_OUTCOME_MISMATCH`; for **PMID 41653003**, a REFUTE prediction with a positive abstract summary triggers `POSSIBLE_MODEL_REFUTE_OUTCOME_MISMATCH`.
5. Separates negative results, mixed outcomes, possible benefits and results that were not extracted. **`NO_DEMONSTRATED_BENEFIT` must not be interpreted as proof of no treatment effect.**
6. Shows original predictions and scores unchanged; all free-text sources remain `NOT_ANNOTATED`, and claim truth remains `NOT_ESTABLISHED`.

## Known limits

- Rule-based extraction **is not evaluated for accuracy** outside 22 unit tests on small representative samples. Passing those tests is *not* clinical validation.
- Numeric effect sizes, 95% CIs, P values and trial risk-of-bias are **not** validated. For now the extraction is qualitative, not a meta-analysis.
- Inferred design can still be wrong. A publication can summarize several trials; human review of methods is needed.
- The PubMed collection remains a limited local set of **abstracts**, not the full research literature or full text.
- The local server binds to `127.0.0.1` only and uses the same bounded JSON API and source SQLite snapshot as v0.1.
- PubMed retraction/correction relationships cannot be fully inferred from the original pilot's metadata; check PubMed's current record before citation.

## Expected behavior on five regression cases

| PMID | Study design signal | Abstract result signal | Note |
|---|---|---|---|
| 28522181 | RCT | BENEFIT_REPORTED | Selected trial population, not all ALS |
| 41653008 | POST_HOC_OR_SECONDARY_ANALYSIS | POTENTIAL_BENEFIT_ONLY | Reanalysis of Study 19/16; not new RCT |
| 41653003 | POST_HOC_OR_SECONDARY_ANALYSIS | BENEFIT_REPORTED | Abstract claim conflicts with model REFUTE |
| 33109706 | POST_HOC_OR_SECONDARY_ANALYSIS | MIXED_OR_ENDPOINT_DEPENDENT | King's vs MiToS results differ |
| 35006266 | OBSERVATIONAL_STUDY | NO_DEMONSTRATED_BENEFIT | Abstract conclusion conflicts with model SUPPORT |

All signals are **heuristic, abstract-only** and require case-level verification; the table is a target for regression, not a validated independent test set.
