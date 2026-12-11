# SplotDB — held-out PubMed set for Quantitative Evidence v0.3

The v0.3 extraction rules were developed on `data/pubmed_pilot/papers.jsonl` (327 papers), so precision and recall measured on that corpus are optimistic. This set repeats the same retrieval process on papers the rules have never seen.

## Sampling design
- **Queries.** The same 3 queries as the development corpus, processed in the same order.
- **Estimand.** For each query, the Best Match (relevance) ranks that follow the development papers, as of the retrieval date. These are not random draws from a deep pool. Within one query, development papers differ strongly by rank and year: in the clinical-trial query, rank thirds hold 15 / 10 / 5 papers with effect estimates or intervals. A random deep draw would therefore measure a different population.
- **Exclusions.** A PMID that is in the development corpus, or that was already selected for an earlier query, is skipped. This is the same first-query-wins rule the development merge applied, so a paper that matches two queries stays eligible for the second one if the first did not select it.
- **Skipped records.** Records without an abstract are skipped. Comments, errata, retractions and updates that point to a development paper are excluded.
- **Oversampling.** The clinical-trial query is oversampled ×3 (`--query-scale 2=3`). Effect estimates and intervals come almost entirely from it, and a 1× set would give too few to measure their precision; at 1× the power to detect a drop from 0.95 to 0.85 is about 0.2–0.3. Per-query weights are in the manifest.
- **Leakage flags.** Every paper gets leakage flags but is not dropped:
  - a trial registry ID shared with the development corpus (NCT, EudraCT, ISRCTN, …, `MCI186-19`);
  - a DOI already in the development corpus;
  - a title with token Jaccard ≥ 0.7 to a development title.

  Report results both with and without flagged papers.
- **Contact.** NCBI is contacted anonymously, with the tool name only and no e-mail, at ≥ 0.5 s between requests.

## Run

```bash
python -m unittest tests/test_splotdb_pubmed_heldout_v01.py tests/test_run_quantitative_heldout_v01.py -v
python tools/splotdb_pubmed_heldout_v01.py --prepare-only
python tools/splotdb_pubmed_heldout_v01.py            # writes data/pubmed_heldout_v01/ atomically
python tools/run_quantitative_heldout_v01.py          # offline
```

`data/pubmed_heldout_v01/` holds three files:
- `papers.jsonl`: ingest schema plus a `heldout` block with query index, relevance rank, leakage flags and registry IDs;
- `pool.jsonl`: every retrieved PMID with its rank and status (SELECTED, DEV, EARLIER_QUERY, NO_ABSTRACT, NOT_RETURNED, COMMENT_OR_CORRECTION_OF_DEV, NOT_REACHED);
- `manifest.json`: hashes and per-query report, including how far the development papers' ranks have drifted since their retrieval.

The fetcher stops and writes nothing in these cases:
- an ESearch error or ignored query phrase;
- an EFetch batch that comes back empty;
- a shortfall, unless `--allow-shortfall` is given.

`run_quantitative_heldout_v01.py` then:
1. verifies the snapshot (manifest hashes, the frozen development corpus hash, PMID disjointness);
2. refuses unless the extractor code and its dependencies match the frozen v0.3 development build;
3. writes the extraction to `runs/pubmed_heldout_eval_v01/extraction/`;
4. builds the out-of-sample gold packet `data/quantitative_gold_review_v02_heldout.jsonl` and `tools/quantitative_gold_review_v02_heldout.html` (`in_sample: NONE`);
5. writes `heldout_report.json`.

## Reading the diagnostics
- **`cue_rejection`** is the share of statistical cues (p, interval, effect and association labels) that no rule accepted.

  | Kind | Development | Rejected cues |
  |---|---|---|
  | P_VALUE | 1/127 | 0.8% |
  | INTERVAL | 0/54 | 0% |
  | EFFECT | 8/48 | 16.7% |
  | ASSOCIATION | 2/17 | 11.8% |

  A clearly higher share on held-out papers suggests rules fitted to development wording. It is a screening signal only.
- **`standardised_mention_rates`** re-weights held-out per-paper rates to the development mix of query × year band × structured abstract. It describes extraction volume, not correctness. Raw mention counts are **not** compared, because they mostly reflect composition.
- **Overfitting.** Only the manual gold review of the held-out packet (README_QUANTITATIVE_GOLD_REVIEW_v02.md) measures out-of-sample precision and recall.

## Limitations
- The estimand is "the next relevance ranks as of the retrieval date". Best Match ranking changes over time; see `development_ranks_now`.
- Trials and abstract templates recur across papers, so leakage flags catch shared registry IDs and near-duplicate titles but not every shared template.
- Public abstracts only, with group-level statistics; no patient data. No e-mail or other personal data is sent or stored.
