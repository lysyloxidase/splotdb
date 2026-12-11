# SplotDB SciFact – audit of MedCPT reranking

Source: scifact_rerank_results.zip uploaded by the user; 300 claims, existing SciFact test split.

- Retrieval candidate pool: 50 HNSW + 50 BM25 per claim, average union 85.63 distinct candidates.
- The corpus is unchanged; query relevance labels (gold document IDs) are evaluated after ranking only.
- RRF recall@10: 0.8269, nDCG@10: 0.6903, 48 claims with no labeled evidence in top 10.
- MedCPT recall@10: 0.9062, nDCG@10: 0.7918, 25 claims with no labeled evidence in top 10.
- Among MedCPT’s 25 misses: 11 gold documents were absent from the candidate union; 14 gold documents were present but ranked lower than top 10.
- MedCPT recovered 26 RRF misses but lost 3 previous RRF successes.
- Per-query nDCG: 87 improved, 28 worsened, 185 unchanged.
- median candidate retrieval 40.34 ms; median cross-encoder reranking 7349.47 ms.

**Interpretation:** Relevance != support/refute. These are exploratory benchmarks because the SciFact test set has been repeatedly examined. No out-of-sample reliability claim is warranted. The new budget script can test 10/20/40 candidates for a cheaper reranker, while 11 retrieval misses need separate investigation.
