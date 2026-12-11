# SplotDB Quantitative Evidence v0.3

Additive, offline extractor of explicit numeric mentions. Requires Clinical Evidence v0.1/v0.2 modules. Python standard library only; no SQLite, model, network or corpus changes. Tools v0.1/v0.2 and runs `pubmed_quantitative_v03` (made by tool v0.1) and `pubmed_quantitative_v04` (tool v0.2) are left untouched, because Outcome Linking v0.1 and PICO Review v0.1 pin their SHA-256.

```bash
python -m unittest discover -s tests -p 'test_splotdb_quantitative_evidence_v03.py' -v
python tools/splotdb_quantitative_evidence_v03.py --output runs/pubmed_quantitative_tool_v03
python tools/splotdb_edaravone_regression_v01.py --output runs/edaravone_regression_v01   # optional, --live-check
```

Run directories are now named after the tool version (`*_tool_v03`), so they cannot be confused with the old run suffixes.

## Changes vs v0.2
- **Effect estimates.** The following now match:
  - JAMA/NEJM forms: `HR, 0.36`, `hazard ratio, 0.48`, `difference, 1.2 points`, `win ratio of 0.91`, `difference in proportions was 0·00`.
  - `LS mean difference`, `mean ratio`, `IRR`, `DRR`, `Cliff's delta`.
  - `adjusted`/`unadjusted` prefixes, kept in `measure_as_written`.
  - The unit is included in `raw`/`parsed.unit`, so Outcome Linking can bridge `points; 95% CI`.
  - Bare `difference` and abbreviations written without `=`/`:` are accepted only when a CI, SE or p follows within 60 characters. Otherwise they go to `rejected_candidates.jsonl`.
- **New kinds.**
  - `ASSOCIATION_ESTIMATE`: r, rs, ρ, AUC, ROC-AUC; range-checked.
  - `CREDIBLE_INTERVAL`: Bayesian intervals, no longer silently dropped.
  - `ANIMAL_COUNT`: explicit mice, rats or animals.
- **Intervals.** The following now match:
  - bounds carrying `%` or a unit;
  - `CI of win ratio`;
  - thousands groups (`1,234 to 2,000`).

  Normalized `lower`/`upper` are added next to the as-written bounds, and the reversed-bounds flag is kept.
- **P values.** The following are now handled:
  - `× 10−4` notation is parsed; an unparseable variant is never truncated to the mantissa;
  - a decimal comma (`p=0,05`) and p ranges (`0.001-0.01`) are no longer misread;
  - `:` is accepted only after `p-value`;
  - a lost superscript (`p values <10-7`) is recorded as rejected, with `possible_value`.

  All 126 v0.2 p-values are reproduced with identical spans and values (corpus regression test).
- **Counts.**
  - Up to four modifier words are allowed (`424 unrelated Chinese sporadic ALS subjects`).
  - More units are recognised: persons, controls, cases, carriers, donors and others.
  - Spelled-out numbers (`Seventy subjects`) are recognised.
  - `X of Y` and `X/Y` are kept as one row with the numerator. The denominator is never emitted alone.
  - `In the trial 120 patients` is no longer dropped; only capitalised `Study 16` identifiers are.
  - Every count gets a `count_role_hint` and a `count_role_cue`. The hint is a cue-word heuristic (screened, total, arm/control, event, proportion denominator, other study, animal, …), not a verified role.
- **Robustness.** Hostile input no longer aborts a run: huge exponents, Unicode case-folding tricks ('ſix'), and over-long digit runs are all handled. ASCII regex semantics give the same results on Python 3.9 and 3.14. Per-character overlap masks keep the runtime linear: 64k characters take about 2 s, down from 119 s.
- **Silent wrong values blocked.** Space-thousands ('10 000'), multipliers ('Two hundred and fifty'), 'p = 1 10−4', 'p=0.05%' and identifier dashes ('TDP‒43') are now rejected or skipped instead of being misparsed.
- **More forms recognised.**
  - measure–value gaps ("Cliff's delta comparing the two groups was 0·039", "median DRR … was 1.04"), with a companion statistic required;
  - 'difference (7.92 points; 95% CI…', where a unit is required;
  - 'N (x%) patients' and elided nouns ('69 were randomized', noted as `COUNT_NOUN_ELIDED`), whose role comes from the verb;
  - spelled-out numerators and 'out of';
  - 'P＜', 'P interaction' and 'P-trend'.
- **Consistency flags.** `RATIO_INTERVAL_INCONSISTENT` and `ESTIMATE_OUTSIDE_INTERVAL` are set on estimates. The note `NO_LABELLED_ESTIMATE_BEFORE` is set on orphan intervals.
- **Unicode.** U+2010/2011/2012/2014 and other minus/dash variants are accepted without rewriting the source. The row gets the note `NON_ASCII_DASH_INTERPRETED`.
- **No silent drops.** Overlaps between kinds are resolved by priority (p > interval > effect > association > count). Every discarded match and every unparsed statistical cue goes to `rejected_candidates.jsonl` with a reason code.
- **Advisory information goes to `notes`, never to `flags`.** Examples: FDR/adjusted p, `all p`, `minimal p`, approximate values, inline `Results:` heading. Outcome Linking v0.1 treats any flag as a link blocker.
- **Scope.**
  - `KEY RESULTS`/`MAIN RESULTS` map to `RESULTS_SECTION`.
  - `RESULTS AND CONCLUSIONS`/`METHODS AND FINDINGS` map to `MIXED_RESULTS_SECTION`.
  - `RECENT FINDINGS` (reviews) stays `OTHER_OR_UNKNOWN_SECTION`.
  - Unstructured abstracts map to `UNSTRUCTURED_ABSTRACT`, or to `RESULTS_SECTION` after an inline `Results:` heading.
- **`summary.json`.**
  - Added: `schema_version`, tool and dependency SHA-256, run parameters, Python version, per-file output SHA-256/row counts, `mentions_by_scope_and_kind`, `flags_by_kind`, `notes_by_kind`, `count_role_hints`, `rejected_by_reason`.
  - The keys read by Outcome Linking keep their meaning.
  - The edaravone design/outcome regression moved to `tools/splotdb_edaravone_regression_v01.py`. A malformed live response there is now recorded instead of crashing.
- **CSV.** Adds `mention_id`, section offsets, role hint and notes, so rows join back to JSONL unambiguously.

## Effect on the local 327-paper corpus
| | v0.2 (run v04) | v0.3 |
|---|---|---|
| EFFECT_ESTIMATE | 9 | 40 |
| CONFIDENCE_INTERVAL / CREDIBLE_INTERVAL | 47 / – | 50 / 4 |
| ASSOCIATION_ESTIMATE | – | 15 |
| SAMPLE_SIZE_MENTION | 170 | 270 |
| P_VALUE | 126 | 126 (identical span and value) |
| Rejected candidates kept for review | 0 (silently dropped) | 14 |
| Outcome Linking v0.1 candidates (CI and p / partial / estimate only) | 9 (6/3/0) | 40 (22/12/6) |
| Unlinked P / CI after linking | 117 / 41 | 100 / 20 |

### Independent check (AI reviewers, not a gold standard)
- **New statistics.** 45 of the first 48 new effect, association and interval rows were judged faithful. Two of the three disputed rows are 'mean ratio' values the source itself mislabels; one of them now carries `RATIO_INTERVAL_INCONSISTENT`. The third is an ML ROC-AUC.
- **Counts.** All 257 count spans parsed correctly, and 255 are real counts of people or animals.
- **Role hints, against blind labels.** Agreement with a role was 56% before tuning and 60% after tuning on the same labels, so the second figure is optimistic. For `ENROLLED_OR_TOTAL`, precision was 67% and is now 68%; recall was 57% and is now 73%. Treat the hint as a sort key for review, not as a sample size.

## Limitations
- Regex rules remain conservative and incomplete. The following are not extracted:
  - bare bracketed estimates (`0·32 [0·14-0·73]`);
  - implied intervals without a `CI` label;
  - unlabelled point estimates ('2 percentage points (95% CI…');
  - per-arm counts written as '35 in the X group' or 'placebo (23)'.
- A bare 'difference' with its p-value earlier in the sentence is rejected, and queued as `NO_ADJACENT_INTERVAL_SE_OR_P`.
- `count_role_hint` is a heuristic of about 60% agreement. `SAMPLE_SIZE_MENTION` is not a study total. `adjusted_as_written` is true only when the text says so. Nothing is linked to endpoints or PICO.
- The tests use synthetic cases and development examples from this corpus, not a held-out validation set.
- Using v0.3 mentions downstream requires a new Outcome Linking run and new PICO seeds. Offsets and the parsed shape changed, so existing `pico_ai_seed_v01.jsonl` entries do not carry over.
- No claim truth, significance or clinical conclusions. Values are not clinically validated and must not inform treatment decisions.

## Downstream runs on v0.3
- `runs/pubmed_outcome_linking_tool_v03` comes from Outcome Linking v0.1, with source offsets and hashes verified: 40 candidates, of which 22 have CI and p, 12 are partial and 6 are estimate-only.
- `runs/pubmed_pico_review_tool_v03` comes from PICO Review v0.1 with an empty seed file (`data/pico_seed_empty_v01.jsonl`): 40 unreviewed packets from 21 papers and 120 unlinked statistics queued. No AI seeds were carried over, because the v0.1 seeds are pinned to run v04 offsets.
- `README_QUANTITATIVE_GOLD_REVIEW_v01.md` describes the manual gold review of this extractor.
