# re-Search — Hybrid Retrieval, Cross-Encoder Reranking & Grounded RAG Engine for CS arXiv

**re-Search** is an end-to-end scientific search and retrieval-augmented generation (RAG) engine over **13,436 Computer Science arXiv papers**, built with **Elasticsearch 8.17**, **SPECTER2 dense embeddings**, **Reciprocal Rank Fusion (RRF)**, **Cross-Encoder reranking (PyTorch & ONNX Runtime INT8)**, and **citation-grounded synthesis with refusal checks**.

---

## Architecture

```mermaid
flowchart LR
    Q["User Query"] --> SC["Spell Correction &<br/>Query Expansion"]
    SC --> BM25["Elasticsearch BM25<br/>(Lexical Top-50)"]
    SC --> EMB["SPECTER2 Encoder<br/>(LRU-Cached 768-d)"]
    EMB --> KNN["Elasticsearch HNSW kNN<br/>(Dense Cosine Top-50)"]
    BM25 --> RRF["Reciprocal Rank Fusion<br/>(k=60)"]
    KNN --> RRF
    RRF --> CE["Cross-Encoder Reranker<br/>(MiniLM-L-6-v2 / ONNX INT8)"]
    CE --> MMR["Normalized MMR<br/>(Optional Diversity)"]
    CE --> RAG["Grounded RAG Synthesizer<br/>(Inline [1] Citations + Refusal Gate)"]
    MMR --> UI["Django Web UI &<br/>/api/search/ JSON API"]
    RAG --> UI
```

---

## Key Features

* **Multi-Stage Hybrid Retrieval:** Combines Elasticsearch BM25 (`docsbm25`) and HNSW dense vector search (`allenai/specter2_base`, 768-dim cosine similarity) via **Reciprocal Rank Fusion (RRF)**, plus Classic TF-IDF (`docstfidf`), Field Search, and a custom recursive-descent **Boolean Query Parser** (`AND`, `OR`, `NOT`, parentheses, quoted phrases).
* **Two-Stage Reranking + ONNX Runtime Optimization:** Reranks top-30 candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2` with PyTorch (CPU/CUDA) and **ONNX Runtime (FP32 & INT8 dynamic quantization)** support, plus score-normalized **MMR** diversity reranking.
* **Grounded RAG Synthesis with Refusal Checks:** Generates inline-cited (`[1]`, `[2]`) answers over top-5 reranked papers with a Cross-Encoder logit + lexical overlap refusal gate for out-of-domain queries, plus automated faithfulness and citation-precision scoring. Works offline out-of-the-box (extractive mode) or with OpenAI / Gemini / Ollama via `.env`.
* **Observability & JSON API:** `/api/search/` and the UI expose per-stage latency telemetry (`bm25_ms`, `embed_ms`, `knn_ms`, `rrf_ms`, `rerank_ms`, `rag_ms`, `total_ms`), plus `/api/health/` and `/suggest/`.
* **Reproducible Engineering:** One-command `docker-compose.yml` for Elasticsearch 8.17, fast bulk indexing CLI (`python manage.py index_papers`) with cached GPU embeddings, unit test suite, and automated benchmark harness (`eval/run_benchmark.py`).

---

## Evaluation & Latency Benchmarks

Measured across **100 abstract-derived scientific queries** (fixed `seed=42`) over all **13,436 indexed CS arXiv papers** on an NVIDIA RTX 3050 6GB Laptop GPU + Elasticsearch 8.17.0 (full report in [eval/BENCHMARK_REPORT.md](eval/BENCHMARK_REPORT.md)):

### 1. Retrieval Quality & End-to-End Latency

| Stage | Recall@10 | Recall@50 | MRR@10 | NDCG@10 | p50 (ms) | p95 (ms) | p99 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF (Classic) | 0.6100 | 0.8000 | 0.4524 | 0.4909 | 65.7 | 92.7 | 104.9 |
| BM25 | 0.9600 | 1.0000 | 0.8617 | 0.8860 | 85.5 | 116.1 | 135.5 |
| Dense (SPECTER2 HNSW) | 0.5200 | 0.6600 | 0.3506 | 0.3901 | 23.9 | 29.2 | 31.1 |
| Hybrid (BM25 + Dense RRF) | 0.9600 | 0.9900 | 0.6227 | 0.7045 | 93.8 | 119.1 | 142.7 |
| **Hybrid RRF + Cross-Encoder** | **0.9900** | **0.9900** | **0.9783** | **0.9813** | **163.4** | **193.5** | **216.5** |

* **+13.5% relative MRR@10** and **+10.8% relative NDCG@10** over BM25 (and **+116% MRR@10** over Classic TF-IDF) at **< 195 ms p95** end-to-end latency.

### 2. Cross-Encoder Inference Benchmark (30 candidates/query)

| Backend | p50 (ms) | p95 (ms) | Throughput (pairs/s) | Speedup vs PyTorch CPU | Top-10 Agreement vs FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pytorch_cpu` | 403.5 | 584.4 | 69.2 | 1.00x | 1.0000 |
| `onnx_fp32_cpu` | 421.6 | 563.7 | 69.3 | 0.96x | 1.0000 |
| **`onnx_int8_cpu`** | **275.1** | **432.1** | **100.2** | **1.47x** | **0.9700** |
| **`pytorch_cuda`** | **51.0** | **69.2** | **528.8** | **7.92x** | **1.0000** |

### 3. Grounded RAG Faithfulness & Refusal

* **In-domain queries (20):** Avg Faithfulness = **0.9925**, Citation Precision = **1.0000**, False Refusal Rate = **0.0000**
* **Out-of-domain queries (10):** Refusal Accuracy = **1.0000** (10/10 refused via Cross-Encoder logit gate)

---

## Quickstart

For full installation, `.env` options, and troubleshooting, see the **[Instruction Manual & Runbook](docs/RUNBOOK.md)**.  
For component-by-component design rationale, latency/compute trade-offs, and Docker vs. API boundaries, see **[Architecture Deep Dive](docs/ARCHITECTURE.md)**.

```bash
# 1. Start Elasticsearch 8.17
docker compose up -d elasticsearch

# 2. Install dependencies & configure environment
pip install -r requirements.txt
cp .env.example .env

# 3. Compute SPECTER2 embeddings & bulk-index 13,436 CS arXiv papers
cd re_search_dir
python manage.py index_papers --recreate --batch-size 128

# 4. Launch web app & JSON API
python manage.py runserver 0.0.0.0:8000
```

Try the JSON API:
```bash
curl "http://localhost:8000/api/search/?q=transformer+self+attention&model=hybrid&rerank=true&ask=true&k=5"
```

Reproduce benchmarks & tests:
```bash
# Unit tests
cd re_search_dir && python manage.py test search_engine -v 2

# Full 100-query retrieval + ONNX + RAG benchmark
python eval/run_benchmark.py --num-queries 100 --with-onnx
```

---

## Project Structure

```text
re-Search/
├── docker-compose.yml                       # Single-node Elasticsearch 8.17
├── requirements.txt                         # Pinned Python dependencies
├── .env.example                             # Config template (ES, ONNX, optional LLM keys)
├── docs/RUNBOOK.md                          # Step-by-step setup & troubleshooting manual
├── eval/
│   ├── run_benchmark.py                     # Retrieval, ONNX FP32/INT8 & RAG eval harness
│   ├── BENCHMARK_REPORT.md                  # Generated benchmark summary
│   └── benchmark_results.json               # Raw benchmark metrics
└── re_search_dir/
    ├── manage.py
    ├── re_search_project/                   # Django settings & URL routing
    ├── templates/                           # Search UI (Hybrid, Field, Boolean, RAG panel)
    └── search_engine/
        ├── es_model.py                      # BM25, Classic TF-IDF, HNSW kNN & Hybrid RRF
        ├── reranker.py                      # RRF, Cross-Encoder (PyTorch/ONNX) & normalized MMR
        ├── rag.py                           # Grounded RAG synthesis, citations & refusal gate
        ├── doc_search_model.py              # Lazy SearchService orchestration & telemetry
        ├── bool_query_parser.py             # Recursive-descent Boolean query parser
        ├── fast_query_expansion.py          # Precomputed term-embedding query expansion
        ├── views.py                         # Web views + /api/search/ & /api/health/
        ├── tests.py                         # Unit tests
        └── management/commands/
            └── index_papers.py              # GPU-batched embedding & ES bulk indexing CLI
```
