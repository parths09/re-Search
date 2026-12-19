# Design Proposal: Full-Text Passage Extraction for Grounded RAG

> **Status:** Design & Discussion (no code changes yet)  
> **Goal:** Upgrade Grounded RAG from abstract-only context (~150–250 words/paper) to **targeted full-text passages** extracted from the actual CS arXiv papers so users can ask deep technical questions (methods, algorithms, complexity, hyperparameters, experimental results).

---

## 1. Key Data Findings from the Corpus

Inspecting the actual workspace corpus (`13,436` CS arXiv papers) revealed two critical facts:

1. **Paper length distribution (500-paper sample):**
   * **Median:** ~5,425 words (~7,000 tokens)
   * **Mean:** ~6,787 words (~8,800 tokens)
   * **p95:** ~15,457 words (~20,000 tokens)
   * **Total corpus:** ~91 million words (~360,000 chunks if chunked at 250–300 words)
   * Passing 5 full papers raw (~45k tokens) into Gemini is slow, expensive, risks TPM rate limits, and suffers from "lost in the middle" degradation.
2. **Important preprocessing catch (`preprocessed_docs/` vs `all_papers_pdf/`):**
   * `preprocessed_docs/` **stripped all digits** during earlier preprocessing (e.g., `2-SAT` → `-SAT`, `November 4, 2018` → `November , `, `[1, 2, 3]` → `[, , ]`). Numbers, accuracy metrics, complexities, and equations are damaged there!
   * `all_papers_pdf/*.txt` preserves **all original numbers, dates, metrics, and symbols** — it only has a vertical arXiv margin watermark (`7\n0\n0\n2...`) and hyphenated line breaks (`-\n`), which are trivial to clean with a fast regex.
   * **Conclusion:** Full-text RAG passage extraction should read from `all_papers_pdf/<id>.txt` (with lightweight cleaning + Reference-section stripping), falling back to `preprocessed_docs/` or abstract only if unavailable.

---

## 2. Architectural Options Compared

### Option A: Two-Stage Hierarchical RAG (On-the-Fly Passage Extraction on Top-K Papers) — **Recommended**

```mermaid
flowchart LR
    Q["User Query"] --> P1["Existing Stage 1+2<br/>Hybrid RRF + Cross-Encoder<br/>(13,436 papers → Top 5 papers)"]
    P1 --> LOAD["Read Full Text of Top 5 Papers<br/>(all_papers_pdf/*.txt, ~5 ms)"]
    LOAD --> CLEAN["Clean Watermark & Strip<br/>References Section"]
    CLEAN --> CHUNK["Sliding-Window Chunking<br/>(~280 words, 50-word overlap<br/>→ ~100–120 chunks)"]
    CHUNK --> PRE["Fast Lexical Pre-Filter<br/>(BM25/TF-IDF in Python, ~2 ms<br/>→ Top 25 chunks)"]
    PRE --> CE["Cross-Encoder Passage Rerank<br/>(Existing MiniLM-L-6-v2, ~45 ms GPU<br/>→ Top 6–8 passages, max 2–3/paper)"]
    CE --> RAG["Gemini Grounded RAG<br/>(~2,000–2,500 words + inline [1] cites)"]
```

* **Methodology:**
  1. Keep the existing paper-level retrieval (`Hybrid RRF + Cross-Encoder`, `~163 ms`) to pick the **top 5 papers**.
  2. **Only when `ask=True`**, load the full text of those 5 papers from disk (`all_papers_pdf/`), clean vertical arXiv watermarks + hyphenation, and truncate everything after the `References` / `Bibliography` header (so bibliography entries don't pollute retrieval).
  3. Split into sentence-aligned **~280-word chunks with 50-word overlap** (~100–120 chunks across 5 papers).
  4. **Fast two-tier passage selector:**
     * *Lexical pre-filter (~2 ms):* Lightweight BM25 / token-overlap over the ~120 chunks → keep top 25 (plus each paper's abstract as a guaranteed baseline chunk).
     * *Neural Cross-Encoder rerank (~45 ms GPU / ~240 ms ONNX INT8 CPU):* Reuse the **already-loaded** `cross-encoder/ms-marco-MiniLM-L-6-v2` to score `(query, chunk)` pairs!
     * Pick **top 6–8 passages** (with a cap of 2–3 per paper for multi-paper synthesis) and pass them to Gemini with paper-level citations `[1]`–`[5]` and section/passage previews.
* **Cost:**
  * **Offline indexing time:** **0 seconds** (no re-indexing!).
  * **Extra RAM / ES Heap / Disk:** **0 MB**.
  * **Extra Online Latency (only when `ask=True`):** **~55 ms on GPU** (~250 ms on CPU ONNX INT8) — negligible compared to the ~1–2s Gemini API call.
  * **LLM Input Cost:** ~2,500–3,200 tokens (small, high signal-to-noise, well within free-tier TPM).
* **Limitation:** Relies on Stage 1+2 finding the right paper in the top 5 (note: BM25 already indexes full `body`, so body-only terms *are* already searchable at Stage 1!).

---

### Option B: Pre-Indexed Chunk-Level Vector Index in Elasticsearch (Full 360k-Chunk Index)

* **Methodology:** Chunk all 13,436 papers offline (~360,000 chunks), embed every chunk with `SPECTER2`, store in a new ES `doc_chunks` index with HNSW `dense_vector`, and run Hybrid RRF directly at the chunk level.
* **Cost:**
  * **Offline embedding time (RTX 3050):** ~1.5–2 hours (27x more texts than paper-level).
  * **Disk & RAM:** ~1.1 GB `.npy` vectors + **~2.5–3.5 GB ES RAM** (requires increasing Docker ES heap from `1 GB` to `4 GB`).
  * **Online Latency:** ~120–180 ms.
* **Pros:** Can find a single paragraph even if the paper's abstract never mentions the topic and BM25 misses it due to pure paraphrasing.
* **Cons:** Heavy laptop RAM/disk footprint and slow 2-hour reproduction time for anyone cloning your repo.

---

### Option C: Elasticsearch Highlighting on Existing `body` Field

* **Methodology:** Request `number_of_fragments: 5, fragment_size: 400` from ES's `body` highlighter for the top-5 papers.
* **Why NOT recommended:**
  1. ES's `body` field was indexed from `preprocessed_docs/`, which **deleted all numbers** (fatal for technical QA on tables, complexities, equations, and metrics).
  2. Pure lexical highlighting misses semantically relevant passages that don't share exact query keywords.

---

## 3. Side-by-Side Comparison

| Dimension | Option A: Hierarchical On-the-Fly (Top-5) | Option B: Full 360k Chunk Index | Option C: ES `body` Highlights |
| :--- | :---: | :---: | :---: |
| **Offline Indexing Cost** | **0s** | ~1.5–2 hours (GPU) | 0s |
| **Extra RAM / ES Heap** | **0 MB** | +2.5–3.5 GB | 0 MB |
| **Extra Query Latency (`ask=True`)** | **~55 ms (GPU)** | ~150 ms | ~10 ms |
| **Preserves Numbers & Equations** | **Yes** (`all_papers_pdf/`) | Yes (if re-indexed from `all_papers_pdf/`) | **No** (`preprocessed_docs/` stripped digits) |
| **Semantic Passage Selection** | **Yes** (Cross-Encoder on chunks) | Yes (HNSW + Cross-Encoder) | No (lexical only) |
| **Reproducibility for Portfolio** | **Excellent** (instant) | Heavy (2h index + 4GB ES heap) | Fast, low quality |

---

## 4. Open Design Decisions to Confirm Before Coding

1. **Choice of Option:** Go with **Option A (Hierarchical On-the-Fly Passage Extraction)**?
2. **Passage Budget:** Top **6–8 passages** (~280 words each, max 2–3 per paper, ~2,000–2,500 words total to Gemini), or configurable via API param?
3. **Refusal Gate & Faithfulness Update:**
   * Update `compute_faithfulness` to verify each sentence against the **extracted passages** (not just abstracts) so faithfulness stays accurate when Gemini cites full-text details!
   * Keep the Cross-Encoder refusal gate using the **best passage logit** (`max(passage_logit, abstract_logit) < -3.0`).
4. **UI Display:** Show a collapsible **"View Extracted Passages"** drawer under the Grounded RAG answer so users can verify the exact full-text paragraphs Gemini read?

---

## 5. Audit of Current PDF Extraction Pipeline & Better Alternatives

### Issues Found in Current `pdftotext` + `preprocess_docs.py` Pipeline
Auditing 200 files in `all_papers_pdf/*.txt` + [fulltext.py](file:///home/parth/Projects/Github_repos/re-Search/fulltext.py) + [preprocess_docs.py](file:///home/parth/Projects/Github_repos/re-Search/preprocess_docs.py):
* **51% (102/200)** contain garbled `(cid:...)` / `\ufffd` characters from broken math fonts and ligatures.
* **52% (104/200)** have the vertical arXiv margin watermark (`v\ni\nX\nr\na`) injected into page 1.
* **100% (200/200)** contain raw form-feed page breaks (`\x0c`), plus `pdftotext` loses section boundaries, flattens tables, and can interleave 2-column layouts.
* `preprocess_docs.py` runs `remove_numbers()`, erasing every metric, date, equation, and algorithm name (`2-SAT` → `-SAT`).

### Comparison of Better Extraction Sources

| Method | Quality (Math / Tables / Sections) | Bulk Cost for 13.4k Papers | Main Gotchas |
| :--- | :--- | :--- | :--- |
| **Raw LaTeX Source** (`arxiv.org/e-print/<id>`) | Excellent (ground-truth `.tex`) | ~11 hrs (arXiv 3s rate limit) | Multi-file `.tar.gz`, custom `\newcommand` macros need `LaTeXML`/`pandoc`; ~5–10% old papers are PDF-only |
| **ar5iv / arXiv HTML5** (`ar5iv.labs.arxiv.org/html/<id>`) | **Excellent** (pre-compiled from LaTeX via `LaTeXML`: `<section>`, `<table>`, `<math alttext="...">`) | ~3–4 hrs bulk, or **< 1s lazy on top-5** | ~10–15% very old papers may fall back to PDF |
| **GROBID / Docling / Marker** (Layout-aware PDF parsers) | Very good (TEI XML / Markdown) | 5–10 hrs + requires re-downloading raw `.pdf`s | Heavy compute; raw `.pdf`s aren't stored locally |

### Recommended Strategy: Lazy `ar5iv` HTML + Local Cache + Cleaned `all_papers_pdf` Fallback
Combined with **Option A (Hierarchical Top-5 Passage Extraction)**:
1. Check local cache (`cache/fulltext_sections/<id>.json`).
2. On cache miss (when `ask=True`), fetch `https://ar5iv.labs.arxiv.org/html/<id>` (compiled directly from LaTeX, preserving sections, tables, numbers, and math `alttext`) with a short timeout and cache the parsed sections locally.
3. On offline / timeout / 404, seamlessly fall back to cleaned `all_papers_pdf/<id>.txt` (stripping vertical watermarks, `(cid:...)`, form-feeds, and `References`).
