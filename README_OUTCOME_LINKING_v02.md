# SplotDB Outcome Linking v0.2 (changes from v0.1)

`tools/splotdb_outcome_linking_v02.py` is a new file. v0.1 stays unchanged because it is hash-pinned in the PICO review chain. The CLI, the adjacency rules, the source verification and the output files are the same as in [v0.1](README_OUTCOME_LINKING_v01.md).

```bash
python -m unittest tests/test_splotdb_outcome_linking_v02.py -v
python tools/splotdb_outcome_linking_v02.py \
  --mentions runs/pubmed_quantitative_tool_v03/numeric_mentions.jsonl \
  --summary runs/pubmed_quantitative_tool_v03/summary.json \
  --output runs/pubmed_outcome_linking_v02
```

## Estimate validity kept apart from linkage completeness (C12)

- In v0.1, a flagged estimate (for example `RATIO_INTERVAL_INCONSISTENT` or `ESTIMATE_OUTSIDE_INTERVAL` from Quantitative Evidence v0.3) got the same `link_status` as a clean one. The flag was visible only inside `estimate.flags`.
- v0.2 still links a flagged estimate. It adds `estimate_validity`, computed in v0.2 against the interval actually linked to the candidate, never copied from extractor flags. The extractor compares an estimate with the first interval within 60 characters, and that interval can belong to another estimate (e.g. `(HR 0.70, p=0.02) and (OR 2.0, 95% CI 1.1-3.0)`).
- `estimate_validity` takes one of these values:
  - `CONSISTENT_WITH_LINKED_INTERVAL`;
  - `FLAGGED:ESTIMATE_OUTSIDE_INTERVAL`;
  - `FLAGGED:RATIO_INTERVAL_INCONSISTENT`, for a ratio measure whose interval has a lower bound ≤ 0;
  - `NOT_CHECKED_NO_LINKED_INTERVAL` or `NOT_CHECKED_NO_VALUE`.
- Association anchors (r, AUC) are checked the same way. Extractor flags stay visible in `estimate.flags`.
- `link_status` still describes only how complete the link is (`CANDIDATE_CI_AND_P`, `CANDIDATE_PARTIAL` or `ESTIMATE_ONLY`).
- The policy for flagged statistics has not changed. A flagged CI, CrI or p value still stops the chain, and that statistic goes to `unlinked_statistics.jsonl`.

## Quantitative Evidence v0.3 mentions

- **`CREDIBLE_INTERVAL`** can follow an estimate in the same way as `CONFIDENCE_INTERVAL`. A candidate links at most one interval. The new field `interval_type` records which kind it is: `CONFIDENCE_INTERVAL`, `CREDIBLE_INTERVAL` or `null`. A credible interval with no link now appears in `unlinked_statistics.jsonl`. v0.1 dropped these from both outputs.
- **`ASSOCIATION_ESTIMATE`** (r, rs, ρ, AUC) can act as an anchor. The new field `anchor_kind` records whether the anchor is an `EFFECT_ESTIMATE` or an `ASSOCIATION_ESTIMATE`. Association anchors are correlations or measures of discrimination, not treatment effects.
- Mention files from v0.2 contain neither kind. For them, v0.2 gives the same candidates and unlinked statistics as v0.1, plus the three new fields. This was checked on `runs/pubmed_quantitative_v04` (9 candidates, unlinked P_VALUE 117 and CONFIDENCE_INTERVAL 41).

## Output additions

- `outcome_candidates.jsonl` and `pico_review.csv` gain three fields: `estimate_validity`, `anchor_kind` and `interval_type`.
- `summary.json` reports `version: v0.2`, plus `mentions_version` and `mentions_schema_version` copied from the quantitative summary.
- `summary.json` adds these counts: `estimate_validity`, `candidate_status_by_validity`, `anchor_kind` and `linked_interval_type`.

On `runs/pubmed_quantitative_tool_v03`, with full source verification:

- **Candidates:** 55 in total, 40 with an effect anchor and 15 with an association anchor.
- **Link status:** 22 `CANDIDATE_CI_AND_P`, 28 `CANDIDATE_PARTIAL` and 5 `ESTIMATE_ONLY`.
- **Estimate validity:** 33 `CONSISTENT_WITH_LINKED_INTERVAL`, 1 `FLAGGED:RATIO_INTERVAL_INCONSISTENT` (the source's mislabelled `mean ratio` with CI −2.64 to 6.54) and 21 `NOT_CHECKED_NO_LINKED_INTERVAL`.
- **Linked intervals:** 31 CI and 3 CrI.
- **Unlinked:** 88 P_VALUE, 19 CONFIDENCE_INTERVAL and 1 CREDIBLE_INTERVAL.

v0.1 produced 40 candidates on the same file and dropped all 4 credible intervals.
