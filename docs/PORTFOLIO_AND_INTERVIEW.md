# VectorForge-RAG: Portfolio and Interview Brief

## 30-second project pitch

VectorForge-RAG is an educational C++ vector database and local retrieval-augmented generation system. It implements brute-force, KD-Tree and HNSW nearest-neighbor search, persists vectors and document chunks, exposes REST endpoints and a browser UI, and uses Ollama embeddings and generation for local RAG. The project focuses on systems engineering: data structures, indexing, persistence, concurrency, API boundaries, reproducible evaluation and containerized operation.

## Architecture walkthrough

1. **Ingestion:** document text is split into overlapping chunks; Ollama produces embedding vectors.
2. **Indexing:** the document database stores chunks and indexes embeddings using HNSW. Small collections can use exact brute-force candidate generation.
3. **Retrieval:** dense candidates are reranked using a weighted semantic and lexical signal. Title matches receive additional weight. A read-only Inspector endpoint and UI expose the individual scores and ranked evidence.
4. **Generation:** the retrieved passages are placed into a constrained prompt; the model is instructed to abstain if evidence is missing and cite passage numbers.
5. **Serving:** a C++ HTTP server exposes vector and document routes; the browser UI calls those endpoints.
6. **Persistence:** versioned binary snapshots use bounded reads and temporary-file replacement with a backup.
7. **Operations:** Docker Compose runs the app and Ollama; the API exposes Prometheus gauges, the public image defaults to read-only mode, and CI runs compile/smoke, ANN and RAG regression jobs.

## Honest measured evidence

The January 2, 2027 768D ANN CI benchmark uses 100 queries and deterministic templated technical text. The first graph configuration reached only 36.2% Recall@10 at 10K even when efSearch increased to 800. Adding HNSW neighbor-diversity selection raised measured Recall@10 to 100% at 10K with efSearch=100; mean query latency was 344.86 microseconds versus 4,691.32 microseconds for exact brute force (about 13.6× faster in that runner). The trade-off is a higher build time: 20.87 seconds at 10K. These are measurements of a generated corpus, not production throughput guarantees.

The latest full 52-query retrieval run reports Hit Rate@3 100%, MRR@3 95.83%, and Context Precision@3 33.33%. The latest Inspector-enabled 10-answer CI sample reports 73.33% answer keyword coverage and 18.34 seconds mean generation time. These sample metrics vary between runs and do not establish factual answer accuracy. Each retrieval query has one labelled relevant title, so the one-positive Precision@3 ceiling is one third. Keyword coverage is not factual accuracy, and the dataset is curated rather than an independent benchmark.

The ANN text generator is deterministic and template-based (20 technical topics with repeated variants). It uses real model embeddings but should not be presented as a production corpus.

## Interview topics to prepare

### HNSW
- Explain hierarchical layers, random level assignment, greedy descent, layer search and neighbor selection.
- Explain the roles of M, efConstruction and efSearch.
- Explain the neighbor-diversity heuristic and why reciprocal neighbor pruning must preserve graph connectivity.
- Discuss approximate recall versus latency and memory.
- Explain why the measured Recall@10 declines as N grows and how you would sweep efSearch and M.

### Hybrid retrieval
- Explain dense candidate generation followed by lexical reranking.
- Explain why reranking cannot recover a relevant item absent from the candidate pool.
- Discuss title weighting, stop-word removal, tokenization, language support and weight calibration.
- Propose BM25 or a sparse index as a second candidate source rather than only a reranking feature.

### RAG evaluation
- Distinguish Hit Rate, MRR, Precision, answer relevance, faithfulness and citation entailment.
- Explain the one-relevant-label limitation and why 0.333 Precision@3 is expected.
- Explain why keyword overlap can penalize paraphrases and reward ungrounded keyword stuffing.
- Propose multiple relevant passages, hard negatives, no-answer cases, source attribution checks and blinded human review.

### C++ and reliability
- Explain mutex scope, index consistency during mutation and the cost of rebuilding HNSW after deletion.
- Explain snapshot versioning, length bounds, temporary files and backup recovery.
- Discuss durability gaps such as fsync, atomic rename guarantees across platforms and crash injection.
- Explain raw pointer ownership in KD-Tree and why copying must be disabled or implemented safely.
- Discuss input size limits, JSON parsing, request timeouts, CORS and public-demo write protection.

### Deployment
- Explain why Compose uses a writable, localhost-bound test service while the public image defaults to read-only mode.
- Explain the Ollama model download and cold-start trade-offs.
- Discuss persistent volumes, root-owned-volume migration, the non-root runtime UID, health checks, Prometheus gauges, logs, resource constraints and secret-free public deployment.

## Strong answer to “What would you improve next?”

I would first address retrieval recall at scale. I would add an efSearch sweep and graph-parameter matrix, report recall/latency percentiles across repeated runs, and test a diverse corpus with multiple relevant labels. I would then add a sparse candidate generator (BM25) and evaluate hybrid candidate fusion separately from reranking. In parallel, I would strengthen the RAG evaluator with citation entailment, abstention cases and human-reviewed answer faithfulness. Finally, I would add persistence crash tests, concurrency stress tests and explicit API payload limits.

## Demo flow (about 4 minutes)

1. Open the live read-only demo and explain the architecture before clicking anything.
2. Search the preloaded 16D vectors using brute force and HNSW; compare the algorithms.
3. On the public read-only app, use the Inspector tab to show semantic, lexical and hybrid ranking scores without changing stored data.
4. Show the document/RAG workflow using a local writable Docker Compose instance.
5. Insert a short document, inspect its retrieved passage, and ask a question answered by that document.
6. Ask a question absent from the indexed content and demonstrate the intended abstention behavior.
7. Close with the real CI benchmark table and explain the recall/build-time trade-off honestly.

Do not claim that public-demo writes work, that the benchmark is production-representative, or that keyword coverage proves factual grounding.
