# re-Search Evaluation & Latency Benchmark Report

- **Corpus:** 13,436 CS arXiv papers (`docsbm25` + `docstfidf`)
- **Queries evaluated:** 100 (abstract-derived scientific queries, seed=42)
- **Embedding model:** `allenai/specter2_base` (`device=cuda`)
- **Reranker model:** `cross-encoder/ms-marco-MiniLM-L-6-v2`

## 1. Retrieval Quality & End-to-End Latency

| Stage | Recall@10 | Recall@50 | MRR@10 | NDCG@10 | p50 (ms) | p95 (ms) | p99 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF (Classic) | 0.6100 | 0.8000 | 0.4524 | 0.4909 | 65.7 | 92.7 | 104.9 |
| BM25 | 0.9600 | 1.0000 | 0.8617 | 0.8860 | 85.5 | 116.1 | 135.5 |
| Dense (SPECTER2 HNSW) | 0.5200 | 0.6600 | 0.3506 | 0.3901 | 23.9 | 29.2 | 31.1 |
| Hybrid (BM25 + Dense RRF) | 0.9600 | 0.9900 | 0.6227 | 0.7045 | 93.8 | 119.1 | 142.7 |
| Hybrid RRF + Cross-Encoder | 0.9900 | 0.9900 | 0.9783 | 0.9813 | 163.4 | 193.5 | 216.5 |

## 2. Cross-Encoder Inference Benchmark (30 candidates/query)

| Backend | p50 (ms) | p95 (ms) | Throughput (pairs/s) | Speedup vs PyTorch CPU | Top-10 Agreement vs FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pytorch_cpu` | 403.5 | 584.4 | 69.2 | 1.00x | 1.0000 |
| `onnx_fp32_cpu` | 421.6 | 563.7 | 69.3 | 0.96x | 1.0000 |
| `onnx_int8_cpu` | 275.1 | 432.1 | 100.2 | 1.47x | 0.9700 |
| `pytorch_cuda` | 51.0 | 69.2 | 528.8 | 7.92x | 1.0000 |

## 3. Grounded RAG Faithfulness & Refusal

- **In-domain queries (20):** Avg Faithfulness = **0.9925**, Citation Precision = **1.0000**, False Refusal Rate = **0.0000**
- **Out-of-domain queries (10):** Refusal Accuracy = **1.0000**
