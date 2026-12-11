# SplotDB Quantitative Evidence v0.2

Incremental update; requires existing Clinical Evidence v0.1 and v0.2 modules.
No changes to SQLite, model weights, or the source corpus. No new Python packages.

## Install from project root
```
unzip -o ~/Downloads/splotdb_quantitative_evidence_v02.zip -d .
python -m unittest discover -s tests -p 'test_splotdb_quantitative_evidence_v02.py' -v
python tools/splotdb_quantitative_evidence_v02.py --output runs/pubmed_quantitative_v04
```
Choose a new output directory if it exists. Output contains summary.json, numeric_mentions.csv
and numeric_mentions.jsonl with source section offsets, hashes and context.

## Changes
- Reject digit suffixes in protein/gene identifiers and numbers following Study/Trial/Phase.
- Recognize compound-library n values as NON_PARTICIPANT_COUNT; flag other unspecified n values.
- Require explicit uppercase abbreviations and assignment for standalone ambiguous effect labels.
- Parse `p< or =0.001` as `<= 0.001`; accept bracketed abbreviations in spelled-out effect estimates and CI.
- Preserve reversed CI bounds and their warning, rather than silently changing source values.
- Optional `--live-check` uses localhost:8768, timeout 60s; common connection/timeout errors
  are recorded without blocking the offline output. Default is offline.
- Existing clinical outcome regression stays unchanged; the unresolved post hoc outcome is not
  automatically corrected or counted as a pass.

## Limitations
Rules are conservative and incomplete; may miss genuine abbreviated estimates or sample sizes.
Context-derived counts and numeric mentions are not validated PICO records, and are not linked to endpoints.
Tests use synthetic cases and examples of errors from the previous output, not a held-out validation set.
The 327-paper source corpus was not supplied to the author; rerun locally to measure changes.
