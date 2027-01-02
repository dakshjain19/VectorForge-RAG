# VectorForge Engineering Notes

This document records reproducible evidence and engineering caveats for the current implementation. It deliberately distinguishes measured results from design intent.

## Current validated revision

- Retrieval PR head: `0bdf4938b34ee3f8a3e01580a4cb0f0944c76a2d`
- Base branch at validation time: `e9db3cbab9343cbc1dddb0d514cd6e323c9ada7b`
- The supplied ANN and full RAG GitHub Actions runs both completed successfully against the PR head.
- The CI job checked out GitHub's PR merge ref `1002730ab05e9c7f6668ca6fed9304a85df928f1`.

## ANN benchmark evidence

The January 2, 2027 workflow generated 10,000 document vectors and 100 query vectors using Ollama `nomic-embed-text`. The source texts are deterministic templated technical records, not a production document corpus. The configured output dimension was 768.

| N | Dimensions | Build (ms) | Queries | K | HNSW Recall@10 | Brute force mean (µs) | KD-tree traversal mean (µs) | HNSW mean (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 768 | 860.43 | 100 | 10 | 0.8350 | 634.38 | 676.52 | 92.61 |
| 5,000 | 768 | 4,347.93 | 100 | 10 | 0.4780 | 3,421.83 | 3,754.96 | 263.04 |
| 10,000 | 768 | 8,665.76 | 100 | 10 | 0.3620 | 8,202.18 | 9,065.18 | 202.07 |

Latency is arithmetic mean over 100 queries on a GitHub-hosted Ubuntu 22.04 runner. HNSW is substantially faster in this measured workload but recall degrades as collection size grows. This is not evidence of a universal speedup or production throughput. KD-tree is invoked with axis pruning disabled in the benchmark, so those timings must be interpreted as a traversal baseline and not as optimized KD-tree performance. The corpus generator repeats 20 topic templates with deterministic variants; it should be complemented with diverse, independently sourced and query-labelled data before making general retrieval claims.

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

With one relevant title per query, perfect precision at K=3 is 1/3, assuming three returned results. The reported context precision is consistent with this label design. The evaluator's PASS/MISS label measures whether the labelled title appears in the top-K results; it does not judge answer truth, citation correctness, abstention quality, or semantic completeness. Keyword coverage is a lexical diagnostic only and must not be described as factual accuracy.

## Retrieval change in PR #1

The PR expands the dense candidate pool, switches to brute-force candidate generation up to 256 stored items, and uses HNSW with a larger search effort at larger sizes. It reranks candidates with 0.78 cosine similarity and 0.22 lexical coverage, with extra weight on terms in titles. The generation prompt instructs the model to rely only on passages and cite passage numbers.

Limitations to investigate:
- The lexical component cannot recover documents missing from the dense candidate pool.
- Fixed 0.78/0.22 weights are not calibrated across embedding models or domains.
- Query tokenization is ASCII-oriented and does not stem, normalize Unicode, or resolve synonyms.
- The generation prompt alone is not a prompt-injection boundary; retrieved text remains untrusted.
- Returned scores are transformed hybrid distances, not calibrated probabilities.

## Security and deployment notes

The application server blocks POST, PUT, PATCH, and DELETE when `PUBLIC_DEMO=true`. The public Docker image sets this environment variable by default. Docker Compose explicitly disables it for a localhost-bound integration environment, so CI can insert and clean up test documents. Keep that Compose port binding restricted to loopback. Do not expose the writable integration service publicly.

The app does not become production-secure solely by setting read-only mode. Review upload size, request limits, CORS allowlists, timeouts, persistent storage, concurrency and service isolation before public write access.

The current hardening branch also adds:
- A 1 MiB HTTP request-body ceiling before parsing or embedding.
- Correct JSON string escaping and Unicode escape decoding; the API smoke test round-trips quotes, backslashes, control characters and emoji.
- A `GET /metrics` Prometheus exposition endpoint with gauges for demo vectors, document chunks, embedding dimensions, Ollama availability and read-only mode.
- A UI read-only badge and hidden mutation controls driven by the server's `readOnly` field. The server-side 403 guard remains the security boundary.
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

1. Improve HNSW recall/latency trade-off with parameter sweeps and independent recall tests.
2. Add a diverse corpus with multiple relevant passages per question and negative/abstention cases.
3. Evaluate generated answer correctness, citation entailment and abstention with blinded human review or a validated judge protocol.
4. Add tests for malformed/oversized requests, concurrent mutation, persistence crash recovery, duplicate IDs and index deletion.
5. Add a retrieval trace response or inspector UI only after defining safe, backwards-compatible API semantics.
