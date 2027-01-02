# VectorForge Engineering Notes

This document records reproducible evidence and engineering caveats for the current implementation. It deliberately distinguishes measured results from design intent.

## Current validated revision

- Retrieval PR head: `0bdf4938b34ee3f8a3e01580a4cb0f0944c76a2d`
- Base branch at validation time: `e9db3cbab9343cbc1dddb0d514cd6e323c9ada7b`
- The supplied ANN and full RAG GitHub Actions runs both completed successfully against the PR head.
- The CI job checked out GitHub's PR merge ref `1002730ab05e9c7f6668ca6fed9304a85df928f1`.

## ANN benchmark evidence

The January 2, 2027 workflow generated 10,000 document vectors and 100 query vectors using Ollama `nomic-embed-text`. The source texts are deterministic templated technical records, not a production document corpus. The configured output dimension was 768.

### Baseline before neighbor-diversity selection

The first efSearch sweep showed that increasing search effort alone did not fix graph connectivity:

| N | efSearch | Recall@10 | Brute force mean (µs) | HNSW mean (µs) |
|---:|---:|---:|---:|---:|
| 1,000 | 50–800 | 83.50% | 788.13 | 87–92 |
| 5,000 | 50 | 47.80% | 3,994.60 | 180.10 |
| 5,000 | 100–800 | 49.30% | 3,994.60 | 220–292 |
| 10,000 | 50–800 | 36.20% | 8,060.26 | 136–145 |

### After neighbor-diversity selection

The C++ HNSW builder now applies the standard diversity heuristic when selecting new and reciprocal neighbors, filling unused degree slots with the nearest remaining candidates. The benchmark sweeps M={8,16,24}, efConstruction={100,200,400}, and efSearch={50,100,200,400,800}. The table below is the M=16, efConstruction=200 slice from the earlier completed artifact:

| N | HNSW build (ms) | efSearch | Recall@10 | Brute force mean (µs) | HNSW mean (µs) | HNSW p50 (µs) | HNSW p95 (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 1,915.63 | 50 | 100% | 466.59 | 124.82 | 121.62 | 170.31 |
| 1,000 | 1,915.63 | 100 | 100% | 466.59 | 283.05 | 284.47 | 334.93 |
| 1,000 | 1,915.63 | 200 | 100% | 466.59 | 445.60 | 436.94 | 498.49 |
| 1,000 | 1,915.63 | 400 | 100% | 466.59 | 574.29 | 574.66 | 595.41 |
| 1,000 | 1,915.63 | 800 | 100% | 466.59 | 691.83 | 690.13 | 708.72 |
| 5,000 | 10,715.66 | 50 | 100% | 2,383.30 | 199.42 | 179.14 | 333.48 |
| 5,000 | 10,715.66 | 100 | 100% | 2,383.30 | 243.56 | 230.69 | 341.61 |
| 5,000 | 10,715.66 | 200 | 100% | 2,383.30 | 368.54 | 357.82 | 508.02 |
| 5,000 | 10,715.66 | 400 | 100% | 2,383.30 | 784.61 | 785.19 | 924.02 |
| 5,000 | 10,715.66 | 800 | 100% | 2,383.30 | 1,522.25 | 1,533.13 | 1,691.67 |
| 10,000 | 20,866.18 | 50 | 97% | 4,691.32 | 241.91 | 226.61 | 365.89 |
| 10,000 | 20,866.18 | 100 | 100% | 4,691.32 | 344.86 | 336.51 | 448.64 |
| 10,000 | 20,866.18 | 200 | 100% | 4,691.32 | 466.76 | 452.95 | 575.74 |
| 10,000 | 20,866.18 | 400 | 100% | 4,691.32 | 721.37 | 704.23 | 913.16 |
| 10,000 | 20,866.18 | 800 | 100% | 4,691.32 | 1,663.01 | 1,651.91 | 2,005.38 |

At 10K, efSearch=100 gives 100% Recall@10 at 344.86 µs mean versus 4,691.32 µs brute force (about 13.6× faster in this runner/workload). efSearch=50 is faster but measured 97% recall; efSearch=200 also reaches 100% recall but is slower. The diversity heuristic improves 10K recall from 36.2% to 100% at efSearch 100, while increasing HNSW build time from roughly 10.4 s to 20.9 s. This is a measured trade-off, not a production guarantee.

The HNSW random-level generator uses a fixed seed of 42. Each configuration is measured once over 100 queries; p50/p95 describe the query sample, not run-to-run variance. The benchmark measures raw ANN search, not the full DocumentDB hybrid reranking endpoint. The source corpus remains deterministic templated technical text (20 topics with repeated variants), not a production customer corpus. Results should be complemented with independent datasets, repeated runs, and a sweep of M/efConstruction before making general retrieval claims. KD-Tree is not timed in the current sweep because cosine distance has no valid axis-aligned pruning lower bound; its earlier full-traversal comparison was not optimized KD-Tree performance.

## RAG evaluation evidence

The full 52-query run inserted 26 curated reference documents. Every query has exactly one labelled relevant title. Results:

| Metric | Result |
|---|---:|
| Hit Rate@3 | 1.0000 |
| MRR@3 | 0.9583 |
| Context Precision@3 | 0.3333 |
| Answer keyword coverage | 0.6026 |
| Generated answers | 52 |
| Mean generation time | 14.4638 s |

With one relevant title per query, perfect precision at K=3 is 1/3, assuming three returned results. The reported context precision is consistent with this label design. The evaluator's PASS/MISS label measures whether the labelled title appears in the top-K results; it does not judge answer truth, citation entailment, abstention quality, or semantic completeness. The answer-generation sample now reports citation presence and citation-index validity (whether each numeric [n] points to a returned context). This is a structural check only: it does not prove the cited passage supports the claim. Keyword coverage is a lexical diagnostic only and must not be described as factual accuracy.

The latest Inspector-enabled PR run repeated retrieval over all 52 questions and generated 10 answers: Hit Rate@3 100%, MRR@3 95.83%, Context Precision@3 33.33%, answer keyword coverage 73.33%, and mean generation time 18.34 s. The 10-answer sample is smaller than the earlier 52-answer run, so keyword coverage and latency should not be compared as a controlled before/after improvement. The CI now uses `pipefail` so evaluator failures cannot be hidden by `tee`.

## Retrieval change in PR #1

The PR expands the dense candidate pool, switches to brute-force candidate generation up to 256 stored items, applies HNSW neighbor-diversity selection during graph construction, and uses HNSW with configurable search effort at larger sizes. It reranks candidates with 0.78 cosine similarity and 0.22 lexical coverage, with extra weight on terms in titles. The generation prompt instructs the model to rely only on passages and cite passage numbers.

Limitations to investigate:
- The lexical component cannot recover documents missing from the dense candidate pool.
- Fixed 0.78/0.22 weights are not calibrated across embedding models or domains.
- Query tokenization is ASCII-oriented and does not stem, normalize Unicode, or resolve synonyms.
- The generation prompt alone is not a prompt-injection boundary; retrieved text remains untrusted.
- Returned scores are transformed hybrid distances, not calibrated probabilities.

## Security and deployment notes

The application server blocks all mutating methods and non-query POST routes when `PUBLIC_DEMO=true`. The read-only POST routes `/doc/search`, `/doc/ask`, and `/doc/inspect` remain available so public visitors can retrieve and inspect indexed evidence without changing stored data. The public Docker image sets this environment variable by default. Docker Compose explicitly disables it for a localhost-bound integration environment, so CI can insert and clean up test documents. Keep that Compose port binding restricted to loopback. Do not expose the writable integration service publicly.

The app does not become production-secure solely by setting read-only mode. Review upload size, request limits, CORS allowlists, timeouts, persistent storage, concurrency and service isolation before public write access.

The current hardening branch also adds:
- A 1 MiB HTTP request-body ceiling before parsing or embedding.
- Correct JSON string escaping and Unicode escape decoding; the API smoke test round-trips quotes, backslashes, control characters and emoji.
- A `GET /metrics` Prometheus exposition endpoint with gauges for demo vectors, document chunks, embedding dimensions, Ollama availability and read-only mode.
- A UI read-only badge and hidden mutation controls driven by the server's `readOnly` field. The server-side 403 guard remains the security boundary.
- A read-only Retrieval Inspector tab and `/doc/inspect` endpoint showing semantic similarity, lexical coverage, hybrid score and ranked passage text; the API response contract for existing search/ask endpoints remains unchanged.
- Container startup ownership repair for existing root-owned data volumes, followed by dropping the server process to UID/GID 10001.
- Primary/backup snapshot fallback for both vector and document stores, with parsing completed in temporary collections before publishing records.

The PR CI evaluates retrieval across all 52 curated questions and samples 10 answer generations to keep repeated pull-request runs practical. The earlier full 52-generation artifact remains a historical result; it is not replaced by the smaller PR-CI sample. The RAG workflow uses shell `pipefail` so a Python evaluator failure cannot be hidden by `tee`.

## Reproducibility commands

```bash
ollama pull nomic-embed-text
python3 benchmarks/generate_embedding_vectors.py --documents 10000 --queries 100 --output ann-vectors.bin
g++ -std=c++17 -O2 -Wall -Wextra -pthread benchmarks/ann_benchmark.cpp -o ann-benchmark
./ann-benchmark ann-vectors.bin

docker compose up -d --build
python3 evaluation/rag_eval.py --base-url http://127.0.0.1:8080 --all-generation
docker compose down
```

The last command removes containers but preserves named volumes. Do not append `-v` to that cleanup command when retaining local test data.

## Priorities

1. Sweep HNSW M and efConstruction next; validate candidate-pool recall as well as Recall@10 and latency percentiles on independent datasets.
2. Add a diverse corpus with multiple relevant passages per question and negative/abstention cases.
3. Evaluate generated answer correctness, citation entailment and abstention with blinded human review or a validated judge protocol.
4. Add tests for malformed/oversized requests, concurrent mutation, persistence crash recovery, duplicate IDs and index deletion.
5. Add a retrieval trace response or inspector UI only after defining safe, backwards-compatible API semantics.
