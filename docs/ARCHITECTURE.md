# re-Search Architecture Deep Dive & Design Decisions

This document explains **what** every component in **re-Search** does, **why** it was chosen over alternatives, **when** it gets triggered, its **latency & computational cost**, and the **measured gain** from our 100-query benchmark over 13,436 CS arXiv papers.

---

## 1. End-to-End Request Flow

```mermaid
flowchart LR
    U["Client / Browser / curl"] --> DJ["Django App (localhost:8000)<br/>Lazy SearchService"]
    DJ --> SC["1. Spell Correction &<br/>Query Expansion (Optional)"]
    SC --> BM25["2a. ES BM25 / TF-IDF<br/>(Docker :9200)"]
    SC --> EMB["2b. SPECTER2 Query Encoder<br/>(LRU-Cached, GPU/CPU)"]
    EMB --> KNN["2c. ES HNSW kNN<br/>(Docker :9200)"]
    BM25 --> RRF["3. Reciprocal Rank Fusion<br/>(Python, k=60)"]
    KNN --> RRF
    RRF --> CE["4. Cross-Encoder Reranker<br/>(PyTorch CUDA or ONNX INT8)"]
    CE --> MMR["5. Normalized MMR<br/>(Optional Diversity)"]
    CE --> RAG["6. Grounded RAG + Refusal Gate<br/>(Gemini / OpenAI / Ollama / Extractive)"]
    MMR --> OUT["HTML UI or /api/search/ JSON"]
    RAG --> OUT
```

---

## 2. Quick Comparison Summary

| Component | Where It Runs | Triggered When | Measured Latency (p50 / p95) | Compute Cost | Measured Gain |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Offline Bulk Indexer** (`index_papers`) | Python CLI → Docker ES | Manual CLI (`manage.py index_papers`) | ~436s cold (13.4k docs); ~50s cached | ~2.5 GB VRAM (batch 128), 100% offline | ~15–20x faster indexing vs single-doc `es.index()`; caches `.npy` vectors |
| **Spell Correction** (`suggest_correction`) | Docker ES | `change=True` (default in Web UI; `False` in API) | ~8–15 ms | Low CPU (trigram/term edit distance) | Recovers misspelled queries ("neurall netwrok" → "neural network") |
| **Query Expansion** (WordNet / SPECTER2 Terms) | Python | `expansion=synonyms` or `embedding` | ~2 ms (WordNet) / ~15–25 ms (99k term matrix) | ~300 MB RAM (`arxiv_term_map.pkl`) | Improves recall for short 1–2 word queries |
| **Lexical Retrieval: Classic TF-IDF** | Docker ES (`docstfidf`) | `model=tf-idf` | 65.7 ms / 92.7 ms | Low CPU (inverted index + Lucene script) | Baseline (`Recall@10=0.61`, `MRR@10=0.4524`) |
| **Lexical Retrieval: BM25** | Docker ES (`docsbm25`) | `model=bm25` or `model=hybrid` | 85.5 ms / 116.1 ms | Low CPU (inverted index + BM25 saturation) | **+57% Recall@10** & **+90% MRR@10** over Classic TF-IDF |
| **Dense Retrieval: SPECTER2 + HNSW kNN** | Python (encode) + Docker ES (HNSW) | `model=dense` or `model=hybrid` | 23.9 ms / 29.3 ms (warm/GPU) | ~440 MB VRAM (`specter2_base`); ~40 MB RAM for 13.4k × 768-d vectors in ES | Captures semantic paraphrases; 3.6x faster than BM25 full-body search |
| **Reciprocal Rank Fusion (RRF)** | Python (`reranker.py`) | `model=hybrid` | < 0.5 ms | Negligible ($O(K \log K)$, $K=50$) | Unifies BM25 + Dense candidate pools (`Recall@50=0.99`) without fragile score tuning |
| **Cross-Encoder Reranker** | Python (PyTorch CUDA or ONNX INT8 CPU) | `rerank=True` (Simple Search / API) | **51.0 ms** CUDA / **275.1 ms** ONNX INT8 / **403.5 ms** PyTorch CPU (30 pairs) | ~90 MB model (`ms-marco-MiniLM-L-6-v2`); 30 forward passes | **+13.5% MRR@10** (`0.8617 → 0.9783`) & **+10.8% NDCG@10** (`0.8860 → 0.9813`) over BM25 |
| **Normalized MMR Diversity** | Python (`reranker.py`) | `diversity=True` (Field/Boolean default; Simple optional) | ~1–3 ms | ~32 MB RAM (precomputed doc-doc parquet); $O(k^2)$ | Prevents near-duplicate papers from crowding top-10 |
| **Grounded RAG + Refusal Gate** | Python + Gemini API (or Offline Extractive) | `ask=True` | ~1–2s (Gemini API) / ~3 ms (Extractive) | 1 LLM API call (or ~0 CPU offline) | **0.9925** faithfulness, **1.00** citation precision, **1.00** OOD refusal accuracy |

---

## 3. Component-by-Component Deep Dive

### 3.1 Elasticsearch 8.17 (`docsbm25` & `docstfidf`)
* **What it does:** Serves as the unified search & storage engine holding all 13,436 CS arXiv papers (`title`, `author`, `abstract`, `body`, `category`, completion fields, trigram spell-check fields, and 768-dim `dense_vector` embeddings).
* **Why Elasticsearch instead of FAISS / Qdrant / Pinecone + Postgres?**
  * *Single operational datastore:* Elasticsearch 8.x natively supports **BM25 inverted indexes, custom English stemming analyzers, highlighting, fuzzy autocomplete, spell-check, Boolean DSL, AND HNSW kNN vector search** in one container.
  * *Why not FAISS alone?* FAISS is an in-memory vector library — it has no persistence, no lexical BM25, no Boolean/field filtering, and no highlighting.
  * *Why not a separate vector DB (Qdrant/Milvus/Pinecone)?* Adding a second database introduces dual-write sync bugs and extra containers for a 13.4k-document corpus where ES HNSW already runs in `< 10 ms`.
* **When it triggers:** Every search, autocomplete (`/suggest/`), health check (`/api/health/`), and indexing job.
* **Cost & Gain:** ~1 GB JVM heap (`-Xms1g -Xmx1g`), ~50–100 ms lexical queries, `< 15 ms` HNSW kNN. BM25 alone jumps from Classic TF-IDF's `NDCG@10 = 0.4909` to `0.8860` because BM25 applies term-frequency saturation and document-length normalization (critical for long scientific PDFs).

---

### 3.2 Dense Embeddings (`allenai/specter2_base`) + Query LRU Cache
* **What it does:** Encodes paper `title + abstract` (offline during `index_papers`) and incoming user queries (online) into L2-normalized 768-dimensional vectors for cosine HNSW search.
* **Why `SPECTER2` instead of `all-MiniLM-L6-v2` or OpenAI `text-embedding-3-small`?**
  * *Domain specialization:* `allenai/specter2_base` is trained specifically on **scientific paper citation graphs** (Semantic Scholar / arXiv), so it understands academic terminology ("attention", "diffusion", "zero-shot", "NP-hard") far better than general web embeddings.
  * *Zero API cost & local privacy:* Runs locally on GPU (~6 ms/query) or CPU (~25 ms/query) with no per-token billing or network latency.
* **When it triggers:**
  * *Offline:* Once during `python manage.py index_papers` (cached to `embeddings/doc_embeddings_specter2.npy` so re-indexing skips GPU encoding).
  * *Online:* On `model=dense` or `model=hybrid` queries (bypassed on LRU cache hits for repeated queries via `@lru_cache(maxsize=512)`).
* **Cost & Gain:** ~440 MB GPU VRAM (or RAM on CPU); `23.9 ms` p50 end-to-end dense retrieval. Notice in our benchmark that **Dense alone** scored `MRR@10 = 0.3506` on abstract-derived queries (where exact technical terms matter), proving why **Dense should complement BM25 rather than replace it**.

---

### 3.3 Reciprocal Rank Fusion (RRF)
* **What it does:** Combines the top-50 BM25 lexical hits and top-50 SPECTER2 dense hits into a single candidate list using rank positions only:
  $$\text{RRF}(d) = \sum_{i \in \{\text{bm25}, \text{dense}\}} \frac{1}{k + \text{rank}_i(d)}, \quad k = 60$$
* **Why RRF instead of weighted linear score combination (`α * bm25 + (1-α) * cosine`) or ES built-in RRF?**
  * *Scale invariance:* BM25 scores are unbounded (`[0, ∞)`) and vary wildly per query length, while cosine similarity is bounded in `[0, 1]`. Linear blending requires fragile per-corpus tuning; RRF uses only ranks and works reliably out of the box.
  * *Why Python RRF instead of Elasticsearch's built-in `rrf` retriever?* Elasticsearch's native `rrf` retriever is gated behind a **paid Enterprise license**, whereas client-side RRF over 50+50 hits in Python takes **< 0.5 ms** and works on the free Basic/OSS tier.
* **When it triggers:** Whenever `model=hybrid` (the default on Simple Search and `/api/search/`).
* **Cost & Gain:** `< 0.5 ms` CPU. Notice an insightful benchmark finding: **un-reranked RRF (`MRR@10 = 0.6227`) actually had lower MRR@10 than BM25 (`0.8617`)** because equal weighting (`1:1`) let weaker dense-only ranks pull down exact BM25 #1 matches — **but RRF preserved `Recall@50 = 0.9900`** while injecting semantic candidates so the Cross-Encoder could push final `MRR@10` to **`0.9783`**! *(Classic two-stage IR design: Stage 1 optimizes Recall; Stage 2 optimizes Precision/MRR.)*

---

### 3.4 Two-Stage Cross-Encoder Reranker (`ms-marco-MiniLM-L-6-v2`) + ONNX Runtime INT8
* **What it does:** Takes the top-30 candidates from Stage 1 and feeds each `(query, title + abstract)` pair jointly through a 6-layer MiniLM Transformer, enabling **full token-by-token cross-attention** between every query word and every document word.
* **Why a Cross-Encoder instead of a Bi-Encoder or an LLM Reranker (e.g. GPT-4/Gemini)?**
  * *Vs. Bi-Encoder:* Bi-encoders compress query and document independently into single vectors, losing fine-grained term interactions. Cross-encoders attend across both simultaneously, yielding a massive precision jump.
  * *Vs. LLM Reranker:* An LLM listwise reranker costs 1,000–3,000 ms and API money per query; MiniLM-L-6-v2 runs locally in **51 ms on RTX 3050** (or **275 ms on CPU with ONNX INT8**).
  * *Why ONNX Runtime INT8?* Dynamic INT8 quantization replaces FP32 `MatMul` ops with quantized integer kernels on CPU, delivering a **1.47x speedup** (`403.5 ms → 275.1 ms` p50, `69.2 → 100.2 pairs/s`) with **97.0% Top-10 rank agreement** against FP32 — essential when deploying to CPU-only servers.
* **When it triggers:** When `rerank=True` (checked by default in Simple Search and `/api/search/`).
* **Cost & Gain:**
  * *Cost:* `~51 ms` p50 on CUDA (`163.4 ms` total end-to-end p50 / `193.5 ms` p95); `275.1 ms` on CPU INT8.
  * *Gain:* Biggest single quality jump in the entire system — `Recall@10: 0.96 → 0.99`, `MRR@10: 0.8617 → 0.9783` (**+13.5% relative**), `NDCG@10: 0.8860 → 0.9813` (**+10.8% relative**).

---

### 3.5 Score-Normalized MMR (Maximum Marginal Relevance)
* **What it does:** Greedily reorders the top-K results to balance relevance against redundancy:
  $$\text{MMR}(d) = \lambda \cdot \hat{s}(q, d) - (1 - \lambda) \cdot \max_{d_j \in S} \text{sim}(d, d_j), \quad \lambda = 0.8$$
  where $\hat{s}(q, d) \in [0, 1]$ is min-max normalized relevance and $\text{sim}(d, d_j)$ comes from precomputed `doc_doc_*.parquet` matrices.
* **Why normalized MMR?** Without normalization, raw BM25 scores (`~15–40`) dwarf cosine similarities (`[0, 1]`), making `(1 - λ) * max_sim` ineffective. Min-max normalization restores the true trade-off.
* **When it triggers:** Optional toggle (`diversity=True`) in Simple Search / API; enabled by default on Field and Boolean search.
* **Cost & Gain:** `1–3 ms` ($O(k^2)$ for $k=10$); reduces near-duplicate arXiv versions/follow-up papers in the top-10.

---

### 3.6 Grounded RAG Synthesis & Cross-Encoder Refusal Gate
* **What it does:** Synthesizes a 3–5 sentence answer from the top-5 retrieved abstracts with inline `[1]`–`[5]` citations, evaluates faithfulness/citation precision, and **refuses** out-of-domain queries instead of hallucinating.
* **Why a Cross-Encoder logit refusal gate instead of relying only on the LLM prompt?**
  * *Prompt-only refusal is brittle:* LLMs often try to be "helpful" and hallucinate connections when handed irrelevant abstracts.
  * *Model-calibrated gate:* `ms-marco-MiniLM-L-6-v2` outputs raw relevance logits where `< -3.0` corresponds to `< 5%` relevance probability. Refusing before even calling the LLM **saves an entire LLM API call (0 latency, \$0 cost)** on out-of-domain queries and raised our OOD refusal accuracy from **10% → 100%** (10/10) with **0% false refusals** on in-domain CS queries.
  * *Why offline extractive fallback?* Ensures the RAG feature, UI, and unit tests work 100% locally with zero API keys, while automatically upgrading to Gemini (`gemini-flash-latest`), OpenAI, or Ollama when configured in `.env`.
* **When it triggers:** Only when `ask=True` ("Grounded AI Answer (RAG)" toggle or `?ask=true` on `/api/search/`).
* **Cost & Gain:** ~1–2s (Gemini API) or ~3 ms (extractive fallback); **0.9925** avg faithfulness and **1.00** citation precision on in-domain queries, **1.00** refusal accuracy on OOD queries.

---

### 3.7 Django Web App & Lazy `SearchService` Singleton
* **What it does:** Serves the Web UI (`/`, `/field_search/`, `/boolean_search/`), JSON API (`/api/search/`, `/api/health/`, `/suggest/`), and CLI commands (`manage.py index_papers`, `manage.py test`).
* **Why lazy initialization?** Previously, importing `doc_search_model.py` immediately connected to Elasticsearch, loaded 300 MB of pickles, and indexed documents — breaking `manage.py check`, unit tests, and CLI tools. Lazy singleton initialization loads models on first search request only.

---

## 4. Can You Query the Docker Container Directly Instead of the Django JSON API?

**Short answer: Partially.** It depends on which features you want, because the Docker container currently runs **only Elasticsearch (`localhost:9200`)**, while the neural ML models and orchestration run in **Python/Django (`localhost:8000`)**.

### What lives where?

| Capability | Direct Docker ES (`localhost:9200`) | Django JSON API (`localhost:8000/api/search/`) |
| :--- | :---: | :---: |
| BM25 & Classic TF-IDF lexical search | **Yes** | **Yes** |
| Field search, highlighting, autocomplete, spell-check | **Yes** | **Yes** |
| Dense HNSW kNN search | **Only if you pass a 768-d float vector yourself** | **Yes** (encodes query text via SPECTER2 automatically) |
| Custom Boolean syntax (`(A OR B) AND NOT C`) | Requires raw ES JSON DSL | **Yes** (`BooleanQueryParser` translates string → DSL) |
| Hybrid RRF (BM25 + Dense fusion) | **No** (ES native RRF requires paid Enterprise license) | **Yes** |
| Cross-Encoder Reranking (PyTorch / ONNX INT8) | **No** | **Yes** |
| Normalized MMR Diversity | **No** | **Yes** |
| Grounded RAG Synthesis + Refusal Gate | **No** | **Yes** |

### Example: Querying the Elasticsearch Docker Container Directly
You **can** query Elasticsearch directly with `curl` for raw BM25/TF-IDF search, debugging, or index inspection:

```bash
# Direct BM25 lexical query against the Docker container
curl -s -X POST "http://localhost:9200/docsbm25/_search" \
  -H "Content-Type: application/json" \
  -d '{
    "size": 3,
    "_source": ["id", "title", "author", "category"],
    "query": {
      "multi_match": {
        "query": "transformer self attention",
        "fields": ["title^4", "abstract^2.5", "body^2"]
      }
    }
  }'
```

### When to use which?
* Use **`http://localhost:9200`** directly for index inspection (`/_cat/indices`), document counts (`/_count`), or debugging raw BM25/TF-IDF queries.
* Use **`http://localhost:8000/api/search/`** whenever you want the full ML retrieval pipeline (SPECTER2 encoding + Hybrid RRF + Cross-Encoder reranking + Grounded RAG + per-stage latency telemetry).
* *Optional future extension:* If you want the entire stack (including the ML models and Django API) queryable inside Docker with zero host Python setup, you can add a `Dockerfile` + `web` service to `docker-compose.yml` alongside `elasticsearch`.
