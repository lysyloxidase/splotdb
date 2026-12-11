# SplotDB PICO Review v0.2

Changes from v0.1 only. Requirements, inputs, outputs and limitations are unchanged; see `README_PICO_REVIEW_v01.md`. v0.1 is kept as is because its outputs are pinned by hash.

Run from project root:

```sh
python -m unittest discover -s tests -p 'test_splotdb_pico_review_v02.py' -v
python tools/splotdb_pico_review_v02.py --seeds <seed file> --output runs/pubmed_pico_review_v02
```

Quote verification counts every occurrence, including overlapping ones, instead of taking the first. `CONTEXT` quotes are counted in the candidate context. `FULL_ABSTRACT_OPTIONAL` quotes are counted in all sections of the abstract. A quote must occur exactly once. A seed can instead pin one occurrence with an optional `start` (offset in the normalized section, same coordinates as the output `start`) and/or `section_index`. The pinned offset must be an occurrence of the quote, otherwise the run fails. An ambiguous quote stops the run with a `ValueError` naming the candidate, the field, the quote and all `(section_index, start)` hits. In v0.1, a quote repeated within one section was marked `QUOTE_OCCURRENCE_VERIFIED` at its first hit. A `FULL_ABSTRACT_OPTIONAL` quote repeated across sections was skipped without notice. An absent `FULL_ABSTRACT_OPTIONAL` quote is still left null.

The output format is identical to v0.1. For unambiguous seeds, `pico_candidates.jsonl`, `pico_review.csv`, `unlinked_review_queue.jsonl` and `candidate_source_abstracts.jsonl` are byte-identical. The only differences are `summary.json` `version` `v0.2` and one extra limitation line. `tools/splotdb_effect_recovery_v01.py` can read the output directory unchanged.

The default `data/pico_ai_seed_v01.jsonl` is rejected, because 2 of its fields are ambiguous: `34890069:2:183` timepoint `at 28 wk` (offsets 173 and 367 in section 2), and `40354799:2:714` outcome `risk of death` (offsets 687 and 818 in section 2). To run v0.2, use a reviewed seed file that has longer quotes or explicit `start` values for these two fields.
