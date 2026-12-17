# re-Search Instruction Manual & Runbook

This manual walks through setting up, indexing, running, testing, and benchmarking **re-Search** locally.

---

## 1. Prerequisites

* **Docker Desktop** (or Docker Engine + Compose) for Elasticsearch 8.17.0
* **Python 3.10+** (Conda or `venv` recommended)
* **Optional:** NVIDIA GPU with CUDA (speeds up SPECTER2 embedding & Cross-Encoder reranking, though CPU + ONNX INT8 works out of the box)

---

## 2. Environment Setup

### 2.1 Clone & Create Python Environment

```bash
git clone <your-repo-url>
cd re-Search

# Example with Conda
conda create -n research python=3.12 -y
conda activate research
```

### 2.2 Install Dependencies

```bash
# Install PyTorch first (choose CUDA or CPU from https://pytorch.org/get-started/locally/)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Install project requirements
pip install -r requirements.txt
```

> **Elasticsearch Client Version Note:** `requirements.txt` pins `elasticsearch>=8.15.0,<9.0.0` to match the `elasticsearch:8.17.0` Docker image. Do not upgrade the Python `elasticsearch` package to 9.x while running an ES 8.x server.

### 2.3 Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` if needed:
* `ELASTICSEARCH_URL` — defaults to `http://localhost:9200`
* `USE_ONNX_RERANKER` — set `true` to use the INT8 quantized ONNX Cross-Encoder on CPU
* Optional LLM RAG keys: set `OPENAI_API_KEY`, `GEMINI_API_KEY`, or `OLLAMA_BASE_URL` (if none are set, RAG automatically uses the deterministic offline extractive synthesizer with inline `[1]` citations and refusal checks).

---

## 3. Start Elasticsearch

```bash
docker compose up -d elasticsearch
```

Verify Elasticsearch is healthy (wait ~15–20s on first start):

```bash
curl http://localhost:9200
```

You should see JSON output with `"number" : "8.17.0"`.

---

## 4. Index the CS arXiv Corpus

Run the Django bulk-indexing management command from `re_search_dir/`:

```bash
cd re_search_dir
python manage.py index_papers --recreate --batch-size 128
```

What this command does:
1. Loads the 13,436 CS arXiv papers from `arXiv-DataFrame.csv` and `preprocessed_docs/` (falls back to title + abstract if `preprocessed_docs/` is absent).
2. Computes L2-normalized 768-dim `allenai/specter2_base` embeddings and caches them to `embeddings/doc_embeddings_specter2.npy` (subsequent `--recreate` runs reuse the cache in seconds).
3. Bulk-indexes `docsbm25` (BM25 + HNSW `dense_vector`) and `docstfidf` (scripted classic TF-IDF similarity).

**Useful flags:**
* `--max-docs 500` — quick smoke-test subset
* `--batch-size 32` — lower if running on CPU or low-VRAM GPU
* `--skip-embeddings` — lexical-only indexing

---

## 5. Run the Web Application & API

```bash
cd re_search_dir
python manage.py runserver 0.0.0.0:8000
```

### Web UI Routes
* **Simple / Hybrid Search:** `http://localhost:8000/`
  * Pick retrieval model: `Hybrid (BM25 + Dense RRF)`, `BM25`, `Dense (SPECTER2)`, or `TF-IDF (Classic)`
  * Toggle **Cross-Encoder Rerank**, **Grounded AI Answer (RAG)**, or **MMR Diversity**
* **Field Search:** `http://localhost:8000/field_search/`
* **Boolean Search:** `http://localhost:8000/boolean_search/` (supports `AND`, `OR`, `NOT`, parentheses, and quoted phrases)

### JSON API Endpoints

```bash
# Health & index readiness
curl "http://localhost:8000/api/health/"

# Hybrid RRF + Cross-Encoder + Grounded RAG
curl "http://localhost:8000/api/search/?q=transformer+attention+mechanism&model=hybrid&rerank=true&ask=true&k=5"

# Autocomplete suggestions
curl "http://localhost:8000/suggest/?q=neural"
```

---

## 6. Run Evaluation & ONNX Benchmarks

From the repository root:

```bash
# Full 100-query retrieval + latency + ONNX FP32/INT8 + RAG faithfulness benchmark
python eval/run_benchmark.py --num-queries 100 --with-onnx
```

Outputs are written to:
* `eval/benchmark_results.json`
* `eval/BENCHMARK_REPORT.md`

---

## 7. Run Unit Tests

```bash
cd re_search_dir
python manage.py test search_engine -v 2
```

Unit tests cover `BooleanQueryParser`, Reciprocal Rank Fusion (RRF), score-normalized MMR, Grounded RAG citation/refusal checks, and `/api/search/` endpoints without requiring a live Elasticsearch instance.

---

## 8. Troubleshooting

| Symptom | Cause & Fix |
| :--- | :--- |
| `BadRequestError(400, 'media_type_header_exception')` | Python `elasticsearch` client 9.x talking to ES 8.x server. Run `pip install "elasticsearch>=8.15.0,<9.0.0"`. |
| `ConnectionError: Cannot connect to Elasticsearch` | Ensure container is up: `docker compose ps` and `curl http://localhost:9200`. |
| CUDA Out of Memory during `index_papers` | Lower `--batch-size 32` or `--batch-size 16`. |
| Empty search results after starting fresh Docker volume | Run `python manage.py index_papers --recreate` to populate `docsbm25` and `docstfidf`. |
