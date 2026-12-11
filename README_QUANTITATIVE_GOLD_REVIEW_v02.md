# SplotDB — manual gold review of Quantitative Evidence v0.3 (v0.2 design)

This replaces gold review v0.1. That design could not measure what v0.3 changed: its 30 sampled papers held only 4 effect estimates, and its pooled rates ignored sampling weights and paper clustering. In v0.1 the reviewer could also influence which papers counted.

## Design
| Task | What the reviewer does | Size | Used for |
|---|---|---|---|
| Calibration | Phase A + B, as in Recall | 2 papers | Practice only, excluded from metrics |
| Recall | Phase A (blind marking), then phase B (judge the tool's extractions) | 22 papers in 4 strata, 67 extractions | Recall (Horvitz–Thompson weighted), precision of rare kinds |
| Precision | Phase B only: judge the highlighted extractions | 180 extractions | Precision |

- **Recall strata.** The strata combine study design with whether the extractor found an effect estimate, association or interval in the paper (FLAGGED):

  | Stratum | Papers sampled | Papers in corpus |
  |---|---|---|
  | FLAGGED | 5 | 34 |
  | Clinical, not flagged | 6 | 71 |
  | Unknown design, not flagged | 5 | 88 |
  | Other, not flagged | 6 | 134 |

  Every estimate is weighted by N_h/n_h, so the allocation does not bias recall. The quotas keep those weights between about 7 and 22; in simulation, high-weight strata with only 3–4 papers dominated the variance. Papers come in a systematic stratified order: every stratum has a paper within the first 4 and two within the first 8. Each paper unlocks only after the previous one is completed, or skipped with a reason that is exported. The summarizer analyses only the completed/skipped prefix, so the reviewer cannot choose which papers count.
- **Precision.**
  - Census of every effect estimate, association and interval extraction in the corpus: 40 + 15 + 54. Those in recall papers are judged there; the rest are in the Precision task.
  - Simple random samples of 40 p-values and 40 counts from papers outside the recall sample.
- **Blinding.** Phase A marks can only be *retracted* after the reveal, never deleted. Retractions are exported and analysed as a sensitivity check. Statistics noticed after the reveal are recorded as `anchored` and never count toward blind recall. The tool's count-role hint is never shown.
- **Codebook.** [tools/quantitative_gold_codebook_v02.md](tools/quantitative_gold_codebook_v02.md) is the single source for what to mark, span boundaries, verdicts and count roles. The builder embeds the same text in the page.

## Quick start (macOS, from splotdb_project)

```bash
python -m unittest tests/test_quantitative_gold_review_v02.py tests/test_quantitative_gold_review_v02_browser.py -v
open tools/quantitative_gold_review_v02.html
```

1. Read the codebook panel. Do the 2 calibration papers, then compare your marks with the revealed extractions and re-read any rule you got wrong.
2. Do Recall in order.
3. Do Precision. It can be split across sessions.

**Expected effort.** About 2–2.5 hours in total:
- Recall: 22 abstracts plus 67 verdicts, roughly 3–4 minutes per paper. Many unflagged papers have few statistics.
- Precision: 180 verdicts at about 15 seconds each.

The page records opened/revealed/completed timestamps for every paper, so the real time can be checked.

**Saving.** Progress is saved in this browser's localStorage. Export a "Kopia JSON" backup regularly; it can be restored with "Importuj kopię". If a save fails, the page shows a red banner. If the page is open in a second tab, that tab becomes read-only instead of overwriting your work. Closing with unexported changes asks for confirmation. Do not re-save the exported CSV in a spreadsheet; the summarizer does tolerate a BOM and `;` delimiters.

## Summarize

```bash
python benchmarks/summarize_quantitative_gold_review_v02.py --annotations ~/Downloads/quantitative_gold_review_v02_AB_<stamp>.csv
# second reviewer: repeat --annotations with their file to get agreement and an adjudication list
```

Output goes to `runs/quantitative_gold_review_v02_<UTC>/`. Each reviewer's section of `summary.json` contains:

- **Recall** for each kind:
  - three levels: `correct` (found and judged correct), `detected` (same kind), `detected_any` (any kind);
  - Horvitz–Thompson ratio estimate with a 95% interval from the Taylor-linearised variance, with finite-population correction, on the logit scale with t(df = Σ(n_h−1)). In simulation on this design it covered the truth about 94% of the time, against 87% for the earlier bootstrap. The estimate is withheld (`not_estimable`) until every stratum has an analysed paper, because otherwise it would describe a different population. The interval is withheld until every stratum has two;
  - the value with retracted marks excluded;
  - skipped, out-of-order and missing-stratum warnings.
- **Precision** for each kind:
  - census coverage;
  - precision with UNSURE excluded, counted as wrong and counted as correct;
  - Wilson interval on the effective sample size (paper design effect), with finite-population correction for the p-value and count samples, plus the naive Wilson interval for reference;
  - the full verdict breakdown.
- **Count roles**, on correct extractions from the count random sample of the Precision task:
  - hint coverage;
  - accuracy;
  - `ENROLLED_OR_TOTAL` precision/recall among extracted counts;
  - recall of study totals from optional blind roles.

The summary also records provenance: summarizer, packet, extractor and annotation SHA-256.

The run directory also contains:
- `blind_marks_joined.csv`, with every blind mark and its one-to-one matched extraction;
- `adjudication.csv`, with every disagreement between reviewers: verdicts, roles, blind marks found by only one reviewer, span-boundary differences and roles on blind marks. Calibration differences are included and marked with `task`. The agreement section reports kappa for correct-vs-not and for all 5 verdicts, role kappa, blind-mark F1, exact-span agreement and mean span Jaccard, plus a separate calibration block.

The summarizer refuses:
- an edited packet (its content hash is recomputed) or strata that do not match its items;
- annotations from another packet or with an empty packet hash;
- a file with more than one reviewer;
- verdicts on extractions not shown in that paper;
- conflicting duplicate verdicts;
- marks whose offsets do not match the source;
- unknown verdicts or roles.

Every error names the file and line. Files saved from a spreadsheet in cp1250 are read with a recorded warning.

## Interpretation and limitations
- **In-sample.** This packet is built from the corpus the v0.3 rules were developed on, so it records `in_sample: FULL` and its rates are optimistic. In-sample status is decided by PMID overlap with the frozen development corpus (`FULL`, `PARTIAL` or `NONE`). A `PARTIAL` overlap is refused. The out-of-sample packet comes from [README_PUBMED_HELDOUT_v01.md](README_PUBMED_HELDOUT_v01.md) (`in_sample: NONE`). The builder refuses mentions produced by any extractor build other than the frozen v0.3 development run.
- **Small strata.** With 5–6 papers per stratum the recall intervals are wide and only approximate. Treat them as the honest uncertainty of a 22-paper review, not as noise to be ignored.
- **Census versus sample.** Census precision is exact for this corpus. Its interval describes similar papers, not sampling error.
- **One reviewer is preliminary triage.** Publishable numbers need a second reviewer working blind, at least on the recall papers, plus the agreement section and adjudication against the full papers.
- **Text fidelity only.** The review judges whether the abstract text was read faithfully, not whether the results are clinically valid.
- **Data.** The packet holds public PubMed abstracts with group-level statistics only, no individual patient data. Labels stay in the browser and in the exports. Keep notes free of identifying details about real people, and share exports, which carry reviewer initials, only within the team.
