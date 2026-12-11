> **Superseded by [README_QUANTITATIVE_GOLD_REVIEW_v02.md](README_QUANTITATIVE_GOLD_REVIEW_v02.md); do not use v0.1 for new reviews.** Its sample cannot measure effect-estimate precision (4 extractions), its pooled rates ignore sampling weights and paper clustering, and it lets the reviewer choose which papers count.

# SplotDB — manual gold review of Quantitative Evidence v0.3

Objective: measure the **precision and blind recall** of the v0.3 numeric-mention extractor with a human reviewer, replacing the AI-only checks done so far.

The packet holds 30 abstracts drawn by hash order with a fixed seed, independent of what the extractor found:

| Stratum | Papers in packet | Papers in corpus |
|---|---|---|
| Clinical (RCT, clinical trial, observational, post hoc) | 20 | 102 |
| Unknown design | 6 | 91 |
| Other (reviews, preclinical, case reports) | 4 | 134 |

The packet contains 90 tool extractions.

## Quick start (macOS, from splotdb_project)

```bash
python -m unittest tests/test_quantitative_gold_review_v01.py -v
open tools/quantitative_gold_review_v01.html
```

The packet and page are already built. To rebuild them, for example after a new extractor run, remove both files and run:

```bash
python tools/build_quantitative_gold_review_v01.py
```

The page is standalone and works offline. It sends no data anywhere and saves progress in this browser's localStorage. Click "Eksportuj CSV" regularly, because a cleared browser profile loses unsaved work.

## How each paper is reviewed
1. **Phase A (blind).** Select every explicit statistic in the abstract with the mouse and pick its kind:
   - p-value;
   - interval (CI or CrI with both bounds);
   - effect estimate (HR, OR, difference… with a value);
   - association (r, AUC);
   - count of people or animals.

   Select the minimal span, e.g. `HR 0.28`, `95% CI 0.12-0.63`, `43 patients`. Skip ages, doses, durations and descriptive percentages.
2. **"Pokaż ekstrakcje" (show extractions).** The tool's mentions are underlined. Judge each one as Poprawne (correct), Zła wartość/zakres (wrong value or span), Zły rodzaj (wrong kind), To nie statystyka (not a statistic) or Nie wiem (unsure). For counts, also pick the real role. The tool's role hint stays hidden so it cannot anchor you.
3. Statistics you notice only after the reveal can still be added. They are recorded as `anchored` and reported separately, never as blind recall.
4. "Oznacz jako ukończoną" (mark as complete) is accepted only after every extraction has a verdict, plus a role for counts.

You are judging whether the tool **read the abstract text faithfully**, not whether the results are clinically true.

## Summarize the exported CSV

```bash
python benchmarks/summarize_quantitative_gold_review_v01.py --annotations ~/Downloads/quantitative_gold_review_v01_XX.csv
```

Output goes to `runs/quantitative_gold_review_YYYYMMDD_HHMMSS/` and contains:
- `summary.json`, with:
  - precision per kind;
  - blind recall ("found" and "found and judged correct");
  - per-stratum results;
  - count-role accuracy and `ENROLLED_OR_TOTAL` precision/recall;
  - reviewer blind coverage of correct extractions (a check on reviewer recall);
  - Wilson 95% intervals for every rate.
- `blind_marks_joined.csv`, which gives every blind mark one status: FOUND_CORRECT, FOUND_NOT_CORRECT, FOUND_OTHER_KIND or MISSED.

Only completed papers are counted, so partial reviews are fine. The script refuses annotations made on a different packet, and refuses marks whose offsets do not match the source text.

## Interpretation and limitations
- **In-sample, not held out.** The v0.3 rules were developed on this same 327-paper corpus, so these numbers are optimistic. A held-out estimate needs a fresh PubMed pull that neither the rules nor the reviewers have seen.
- **Small sample.** Rely on the Wilson intervals. Per-stratum rates do not transfer to other corpora.
- **One reviewer is preliminary triage.** For publishable numbers, a second reviewer should annotate blind (at least the disputed papers), and disagreements should be adjudicated against the full papers.
- **Data.** The packet contains only public PubMed abstracts with group-level statistics; there is no individual patient data. Labels stay in the reviewer's browser and in the exported CSV. Do not add identifying or clinical details about real people to the notes field.
