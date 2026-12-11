# SplotDB PICO Review v0.1

Offline review seed layer for the nine existing outcome candidates. Requires Clinical Evidence v0.1/v0.2 and Outcome Linking v0.1 installed. No new dependencies, model, database changes or network calls.

Run from project root:

```sh
python -m unittest discover -s tests -p 'test_splotdb_pico_review_v01.py' -v
python tools/splotdb_pico_review_v01.py --output runs/pubmed_pico_review_v01
```

Defaults use the original PubMed corpus, quantitative v04 mentions, and outcome linking v01 candidates/summary. The corpus and mentions SHA-256 must match the recorded audit. All numeric mention offsets and contexts are checked against the source, then candidate linking is reconstructed. Seed interpretations are explicit, AI-generated, tied to the exact candidate context. Optional population/timepoint quotes are copied only if found in the complete local abstract. Exact quote matching is provenance, not semantic validation. No field gets a verified PICO or gold label. This is not a general PICO extraction model; seeds are fixed to the reviewed example records. A changed corpus requires rerunning prior stages and a new seed review. For a different set, provide an empty seed JSONL with `--seeds` to generate unreviewed packets only.

Outputs: `pico_candidates.jsonl` with semantic roles and exact field spans, `pico_review.csv`, `candidate_source_abstracts.jsonl` with six full source abstracts, `unlinked_review_queue.jsonl` with 158 unlinked statistics, and `summary.json`. Output directory must not already exist. Full local source verification is not tested on the user's actual 327 papers here because the full corpus is not available; unit tests use synthetic papers, and all nine provided candidate contexts and reconstructed numeric links were checked. No clinical advice, quantitative pooling, independence verification or scientific truth claim.
