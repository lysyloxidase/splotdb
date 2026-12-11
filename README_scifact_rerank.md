# SplotDB — SciFact biomedical reranking

This experiment compares RRF 50/50 with a biomedical cross-encoder (NCBI MedCPT). It **does not modify SplotDB's code or indexed data**.

## Requirements
Run in the root of the existing `splotdb_project` virtual environment:

```bash
python -m pip install transformers
```

If you already have `transformers`, skip installation. `torch` and `sentence-transformers` are already used by your previous SciFact scripts.

## Quick smoke test (10 queries)

```bash
python benchmarks/benchmark_scifact_rerank.py --limit-queries 10
```

## Full experiment (300 queries)

```bash
python benchmarks/benchmark_scifact_rerank.py
```

The default model `ncbi/MedCPT-Cross-Encoder` is trained for biomedical passage relevance. The code scores the **entire union** of top-50 HNSW and top-50 BM25 candidates, rather than reranking only the top-50 RRF results. This matters because restricting to the RRF top-50 could discard relevant candidate documents before rescoring.

To use the CPU explicitly if Mac MPS errors occur:

```bash
python benchmarks/benchmark_scifact_rerank.py --device cpu --batch-size 4
```

The model may require a substantial initial download and local processing. If interrupted, rerun with `--out-dir` pointed to the experiment directory shown in terminal; the program resumes from its per-query checkpoint (same parameters must be used):

```bash
python benchmarks/benchmark_scifact_rerank.py --out-dir runs/scifact_rerank_<YOUR_RUN_FOLDER>
```

Reports are written to `runs/scifact_rerank_*/summary.csv` and `per_query.csv`.

## Study design and limitations
- **Dataset**: BEIR SciFact test split, 5183 articles and 300 claims.
- **Candidate generators**: SplotDB HNSW (MiniLM query embeddings) and SplotDB BM25, 50 each.
- **Control**: simple equal-weight reciprocal rank fusion, constant 60.
- **Intervention**: biomedical NCBI MedCPT Cross-Encoder scores (higher = more relevant).
- **Endpoints**: Recall@10, nDCG@10, recovery/loss of gold evidence at top-10, p50/p95 latencies.
- **Evidence**: gold qrels indicate relevant articles, **not** support/refute stance. This experiment does not infer entailment or refutation.
- **Leakage warning**: the SciFact test split has already been inspected during prior optimization. Improvements here are exploratory; independent validation is needed for confirmatory claims.
- **Safety**: do not use results for clinical decision-making without independent validation and expert oversight.
- The script uses 512-token paired input max; longer abstracts are truncated by the model tokenizer.
- If inference is too slow, first run with 10 queries. Do not interpret a tiny subset as a representative benchmark.

Model card: https://huggingface.co/ncbi/MedCPT-Cross-Encoder
