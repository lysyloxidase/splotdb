# SplotDB Outcome Linking v0.1

Run from the existing project root (requires installed Clinical Evidence v0.1/v0.2 for source verification):

```bash
python -m unittest discover -s tests -p 'test_splotdb_outcome_linking_v01.py' -v
python tools/splotdb_outcome_linking_v01.py \
  --mentions runs/pubmed_quantitative_v04/numeric_mentions.jsonl \
  --summary runs/pubmed_quantitative_v04/summary.json \
  --output runs/pubmed_outcome_linking_v01
```

The default source is `data/pubmed_pilot/papers.jsonl`. The script checks the reported corpus SHA-256, section hashes, offsets, raw strings and contexts against that source. It checks mention counts against the quantitative summary. Source verification does not validate interpretation of the numeric values. `--mentions-only` skips full-source checking and explicitly reports `MENTION_CONTEXT_ONLY`.

Outputs: `outcome_candidates.jsonl` (candidate estimate/CI/p groups), `unlinked_statistics.jsonl` (unlinked p/CI mentions), `pico_review.csv` (manual review template with blank PICO/timepoint fields), and `summary.json`. The original numeric mentions remain unchanged, including counts. No overwrite of existing output directory. No API, GPU, database writes or new dependencies. Linking uses strict adjacency rules; every link requires manual verification. This is not automated PICO extraction or a meta-analysis. It does not resolve group-specific CI or compare outcomes, assign clinical efficacy, or infer missing effect estimates. The nine candidates from the uploaded v0.2 mentions include six with both CI and p and three partial candidates. Full-source verification was tested on a synthetic fixture only; the actual corpus is available on the user's Mac, not in this package. The package does not contain the user's publication data.
