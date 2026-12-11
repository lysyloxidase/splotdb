# SplotDB Effect Recovery v0.1

Additive, offline audit. Requires Clinical Evidence v0.1/v0.2 already installed, original unchanged PubMed corpus, Outcome Linking v0.1 summary and PICO Review v0.1 output. No model or DB changes. Python standard library plus existing modules.

```
python -m unittest discover -s tests -p 'test_splotdb_effect_recovery_v01.py' -v
python tools/splotdb_effect_recovery_v01.py --output runs/pubmed_effect_recovery_v01
```

Finds only tightly formatted estimate / interval / p tuples in RESULTS or FINDINGS with a previously unlinked p-value. Recognizes uppercase explicit abbreviations without '=' and bare estimates with bracketed bounds. For bare values the measure and interval level/type remain null or unspecified. Prior candidates are not overwritten or merged, all original unlinked records are preserved. Output `review_source_abstracts.jsonl` includes abstracts for all previous candidate and unlinked PMIDs. Source hashes and offsets checked; no clinical validity inferred. This is not a universal extractor, a validated PICO model, or a meta-analysis.

Regression examples: PMID 40354799 (four unlabeled tuples) and PMID 42836993 (HR 0.28). These are known development cases, not independent validation. On the six provided source abstracts, all five were recovered. Full corpus performance must be evaluated locally. Some numerical results are still missed by design.
