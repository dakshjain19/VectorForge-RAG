# VectorForge-RAG: Portfolio and Interview Brief

## 30-second project pitch

VectorForge-RAG is an educational C++ vector database and local retrieval-augmented generation system. It implements brute-force, KD-Tree and HNSW nearest-neighbor search, persists vectors and document chunks, exposes REST endpoints and a browser UI, and uses Ollama embeddings and generation for local RAG. The project focuses on systems engineering: data structures, indexing, persistence, concurrency, API boundaries, reproducible evaluation and containerized operation.

## Architecture walkthrough

1. **Ingestion:** document text is split into overlapping chunks; Ollama produces embedding vectors.
2. **Indexing:** the document database stores chunks and indexes embeddings using HNSW. Small collections can use exact brute-force candidate generation.
3. **Retrieval:** dense candidates are reranked using a weighted semantic and lexical signal. Title matches receive additional weight.
4. **Generation:** the retrieved passages are placed into a constrained prompt; the model is instructed to abstain if evidence is missing and cite passage numbers.
5. **Serving:** a C++ HTTP server exposes vector and document routes; the browser UI calls those endpoints.
6. **Persistence:** versioned binary snapshots use bounded reads and temporary-file replacement with a backup.
7. **Operations:** Docker Compose runs the app and Ollama; the API exposes Prometheus gauges, the public image defaults to read-only mode, and CI runs compile/smoke, ANN and RAG regression jobs.

## Honest measured evidence

The supplied January 2, 2027 ANN CI artifact reports 768-dimensional Ollama embeddings and 100 queries per dataset. At 10,000 records, HNSW mean latency was 202.07 microseconds versus 8,202.18 microseconds for brute force, with Recall@10 of 36.20%. Recall falls from 83.50% at 1,000 records to 36.20% at 10,000; the speed/recall trade-off is the main current engineering challenge.

The full 52-query RAG evaluation reports Hit Rate@3 100%, MRR@3 95.83%, Context Precision@3 33.33%, answer keyword coverage 60.26%, and mean generation latency 14.46 seconds. Each query has one labelled relevant title, so the one-positive Precision@3 ceiling is one third. Keyword coverage is not factual accuracy, and the dataset is curated rather than an independent benchmark.

The ANN text generator is deterministic and template-based (20 technical topics with repeated variants). It uses real model embeddings but should not be presented as a production corpus.

## Interview topics to prepare

### HNSW
- Explain hierarchical layers, random level assignment, greedy descent, layer search and neighbor selection.
- Explain the roles of M, efConstruction and efSearch.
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
3. Show the document/RAG workflow using a local writable Docker Compose instance, not the public read-only service.
4. Insert a short document, ask a question answered by that document, and inspect the returned source passages.
5. Ask a question absent from the indexed content and demonstrate the intended abstention behavior.
6. Close with the real CI benchmark table and explain the recall limitation honestly.

Do not claim that public-demo writes work, that the benchmark is production-representative, or that keyword coverage proves factual grounding.
