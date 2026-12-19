"""
Two-Stage Hierarchical Full-Text Passage Extractor for Grounded RAG.

3-Tier Full-Text Loader (for Top-K retrieved papers only):
  1. Local JSON cache (`cache/fulltext_sections/<id>.json`) — < 2 ms
  2. On-demand `ar5iv` HTML5 (LaTeX-compiled via LaTeXML, preserves math/sections/tables)
  3. Cleaned local `all_papers_pdf/<id>.txt` fallback (strips vertical watermark,
     `(cid:...)` artifacts, form-feeds, and References tail)

Passage Selection:
  - Sentence-aware sliding-window chunking (~280 words, 50-word overlap)
  - Fast lexical pre-filter (~2 ms) -> Top-25 candidate chunks
  - Neural Cross-Encoder reranking (~45 ms GPU) -> Top-6..8 passages (max 2-3/paper)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import logging
import math
import os
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

from bs4 import BeautifulSoup
import requests

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "cache" / "fulltext_sections"

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
    "and", "or", "not", "this", "that", "these", "those", "it", "its",
    "we", "our", "they", "their", "what", "how", "why", "which", "who",
    "when", "where", "can", "could", "would", "should", "do", "does", "did",
}

_SKIP_SECTION_RE = re.compile(
    r"^\s*(references|bibliography|acknowledg(e)?ments?|appendix|funding|ethics)\b",
    re.IGNORECASE,
)

_REF_CUTOFF_RE = re.compile(
    r"\n\s*(?:\d+\.?\s+)?(references|bibliography)\s*\n",
    re.IGNORECASE,
)

_SECTION_HEADER_RE = re.compile(
    r"^(?:(\d+(?:\.\d+)?)\s+)?(Abstract|Introduction|Related Work|Background|Preliminaries|"
    r"Method(?:ology)?|Approach|Model|Architecture|Algorithm|Implementation|"
    r"Experiments?|Experimental Setup|Evaluation|Results?|Discussion|Analysis|"
    r"Limitations|Conclusion(?:s)?|Future Work)\b",
    re.IGNORECASE,
)


def _safe_id(paper_id: str) -> str:
    return paper_id.replace("/", "_").strip()


def _tokenize(text: str) -> List[str]:
    return [
        t for t in re.findall(r"[a-z0-9]+", text.lower())
        if len(t) > 2 and t not in _STOPWORDS
    ]


def clean_pdf_text(raw: str) -> str:
    """Clean raw pdftotext output from `all_papers_pdf/*.txt` while preserving numbers & metrics."""
    if not raw:
        return ""

    # Remove form-feeds, (cid:...) artifacts, and replacement chars
    text = raw.replace("\x0c", "\n")
    text = re.sub(r"\(cid:\d+\)", " ", text)
    text = text.replace("\ufffd", " ")

    # Strip vertical arXiv margin watermark (runs of >= 6 single-character lines)
    lines = text.splitlines()
    cleaned_lines: List[str] = []
    i = 0
    while i < len(lines):
        if len(lines[i].strip()) <= 2:
            j = i
            while j < len(lines) and len(lines[j].strip()) <= 2:
                j += 1
            if j - i >= 6:
                i = j
                continue
        cleaned_lines.append(lines[i])
        i += 1
    text = "\n".join(cleaned_lines)

    # Repair hyphenated line breaks
    text = re.sub(r"-\s*\n\s*", "", text)

    # Truncate References / Bibliography tail (only if past first 40% of paper)
    matches = list(_REF_CUTOFF_RE.finditer(text))
    for m in reversed(matches):
        if m.start() > len(text) * 0.40:
            text = text[: m.start()]
            break

    # Collapse excessive whitespace while keeping paragraph breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_cleaned_text_into_sections(text: str) -> List[Dict[str, str]]:
    """Split cleaned plain text into rough sections using common academic headings."""
    sections: List[Dict[str, str]] = []
    current_heading = "Body"
    current_lines: List[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            if current_lines:
                current_lines.append("")
            continue
        if len(stripped) < 70 and _SECTION_HEADER_RE.match(stripped):
            body = "\n".join(current_lines).strip()
            if len(body) > 80 and not _SKIP_SECTION_RE.match(current_heading):
                sections.append({"heading": current_heading, "text": body})
            current_heading = stripped
            current_lines = []
        else:
            current_lines.append(stripped)

    body = "\n".join(current_lines).strip()
    if len(body) > 80 and not _SKIP_SECTION_RE.match(current_heading):
        sections.append({"heading": current_heading, "text": body})

    if not sections and text.strip():
        sections.append({"heading": "Body", "text": text.strip()})
    return sections


def parse_ar5iv_html(html: str) -> List[Dict[str, str]]:
    """Parse ar5iv HTML5 (LaTeX-compiled) into clean section dicts preserving math alttext."""
    soup = BeautifulSoup(html, "lxml")

    # Replace MathML <math alttext="..."> with inline LaTeX text
    for math_tag in soup.find_all("math"):
        alt = (math_tag.get("alttext") or "").strip()
        math_tag.replace_with(f" {alt} " if alt else " ")

    # Drop bibliography, nav, footer, scripts, styles
    for tag in soup.select("script, style, nav, footer, .ltx_bibliography, .ltx_role_bibliography"):
        tag.decompose()

    sections: List[Dict[str, str]] = []
    for sec in soup.select("section.ltx_section, section.ltx_subsection"):
        heading_tag = sec.find(["h2", "h3", "h4"])
        heading = heading_tag.get_text(" ", strip=True) if heading_tag else "Section"
        if _SKIP_SECTION_RE.match(heading):
            continue

        # Only grab direct paragraph children (avoid duplicating subsection text)
        paras = []
        for p in sec.find_all("p", recursive=True):
            if p.find_parent("section") != sec:
                continue
            txt = re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip()
            if len(txt) > 30:
                paras.append(txt)

        if paras:
            sections.append({"heading": heading, "text": "\n\n".join(paras)})

    return sections


def load_paper_sections(
    paper_id: str,
    abstract: str = "",
    allow_ar5iv: bool = True,
    ar5iv_timeout: float = 2.5,
) -> Tuple[List[Dict[str, str]], str]:
    """
    3-tier loader returning (sections, source_name):
      1. Local JSON cache
      2. ar5iv HTML5 (LaTeX-compiled)
      3. Cleaned local `all_papers_pdf/<id>.txt` -> fallback to `abstract`
    """
    safe = _safe_id(paper_id)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{safe}.json"

    # Tier 1: Local cache
    if cache_file.exists():
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            if data.get("sections"):
                return data["sections"], str(data.get("source", "cache"))
        except Exception:
            pass

    # Tier 2: On-demand ar5iv HTML5 (skip if disabled via env or param)
    env_allow = os.getenv("ENABLE_AR5IV_FETCH", "true").lower() in ("1", "true", "yes")
    if allow_ar5iv and env_allow and paper_id and paper_id != "N/A":
        # ar5iv expects bare ID without version suffix or with version suffix; both work
        ar5iv_id = paper_id.replace("_", "/")
        url = f"https://ar5iv.labs.arxiv.org/html/{ar5iv_id}"
        try:
            resp = requests.get(
                url,
                timeout=ar5iv_timeout,
                headers={"User-Agent": "re-Search/1.0 (academic research tool)"},
            )
            if resp.status_code == 200 and "ltx_document" in resp.text:
                sections = parse_ar5iv_html(resp.text)
                if sections:
                    cache_file.write_text(
                        json.dumps({"source": "ar5iv", "sections": sections}, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    return sections, "ar5iv"
        except Exception as exc:
            logger.debug(f"ar5iv fetch skipped for {paper_id}: {exc}")

    # Tier 3: Cleaned local all_papers_pdf/<safe>.txt
    for folder, src_label in [("all_papers_pdf", "pdf_text"), ("preprocessed_docs", "preprocessed")]:
        txt_path = PROJECT_ROOT / folder / f"{safe}.txt"
        if txt_path.exists():
            try:
                raw = txt_path.read_text(encoding="utf-8", errors="ignore")
                cleaned = clean_pdf_text(raw)
                sections = _split_cleaned_text_into_sections(cleaned)
                if sections:
                    return sections, src_label
            except Exception as exc:
                logger.debug(f"Failed reading {txt_path}: {exc}")

    # Final fallback: abstract only
    if abstract:
        return [{"heading": "Abstract", "text": abstract.strip()}], "abstract"
    return [], "none"


def chunk_sections(
    sections: List[Dict[str, str]],
    chunk_words: int = 280,
    overlap_words: int = 50,
    max_chunks_per_paper: int = 45,
) -> List[Dict[str, str]]:
    """Split paper sections into overlapping ~280-word chunks preserving section headings."""
    chunks: List[Dict[str, str]] = []
    step = max(1, chunk_words - overlap_words)

    for sec in sections:
        heading = sec.get("heading", "Body")
        text = re.sub(r"\s+", " ", sec.get("text", "")).strip()
        if not text:
            continue
        words = text.split()
        if len(words) <= chunk_words:
            chunks.append({"heading": heading, "text": text})
        else:
            for start in range(0, len(words), step):
                piece = " ".join(words[start : start + chunk_words])
                if len(piece.split()) < 30 and chunks:
                    break
                chunks.append({"heading": heading, "text": piece})
                if start + chunk_words >= len(words) or len(chunks) >= max_chunks_per_paper:
                    break
        if len(chunks) >= max_chunks_per_paper:
            break

    return chunks


def _lexical_score_chunks(query: str, chunks: List[Dict]) -> List[float]:
    """Fast BM25-like lexical scoring over candidate chunks (~1-2 ms for ~120 chunks)."""
    q_tokens = _tokenize(query)
    if not q_tokens or not chunks:
        return [0.0] * len(chunks)

    doc_tokens = [_tokenize(c["text"]) for c in chunks]
    n_docs = len(doc_tokens)
    avg_dl = sum(len(d) for d in doc_tokens) / max(n_docs, 1)

    df: Dict[str, int] = {}
    for toks in doc_tokens:
        for t in set(toks):
            df[t] = df.get(t, 0) + 1

    k1, b = 1.5, 0.75
    scores: List[float] = []
    for toks in doc_tokens:
        dl = len(toks)
        tf: Dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        s = 0.0
        for qt in q_tokens:
            if qt not in tf:
                continue
            idf = math.log((n_docs - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5) + 1.0)
            freq = tf[qt]
            s += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / max(avg_dl, 1.0)))
        scores.append(s)
    return scores


def extract_relevant_passages(
    query: str,
    hits: List[Dict],
    reranker=None,
    top_papers: int = 5,
    max_passages: int = 7,
    max_per_paper: int = 2,
    prefilter_k: int = 25,
    allow_ar5iv: bool = True,
) -> List[Dict]:
    """
    Extract the most relevant full-text passages from the top-K retrieved papers:
      1. Parallel 3-tier full-text load (cache -> ar5iv HTML5 -> cleaned all_papers_pdf)
      2. Sliding-window chunking (~280 words, 50-word overlap)
      3. Lexical BM25 pre-filter -> top 25 candidate chunks
      4. Cross-Encoder reranking -> top 7 passages (max 2 per paper)
    """
    selected_hits = hits[:top_papers]
    if not selected_hits:
        return []

    def _load_one(args):
        idx, hit = args
        src = hit.get("_source", {})
        paper_id = str(src.get("id", hit.get("_id", "")))
        abstract = str(src.get("abstract", ""))
        sections, source_kind = load_paper_sections(
            paper_id=paper_id,
            abstract=abstract,
            allow_ar5iv=allow_ar5iv,
        )
        return idx, hit, sections, source_kind

    with ThreadPoolExecutor(max_workers=min(5, len(selected_hits))) as pool:
        loaded = list(pool.map(_load_one, enumerate(selected_hits, start=1)))

    all_chunks: List[Dict] = []
    for paper_idx, hit, sections, source_kind in loaded:
        src = hit.get("_source", {})
        paper_id = str(src.get("id", hit.get("_id", "")))
        title = str(src.get("title", "N/A"))
        author = str(src.get("author", "N/A"))
        abstract = str(src.get("abstract", "")).strip()
        pdf_link = str(src.get("link", ""))
        abs_link = pdf_link.replace("pdf", "abs") if pdf_link else ""

        # Always include abstract as a candidate chunk so summary questions stay strong
        paper_chunks = []
        if abstract:
            paper_chunks.append({"heading": "Abstract", "text": abstract[:1200]})
        paper_chunks.extend(chunk_sections(sections))

        for ch in paper_chunks:
            all_chunks.append(
                {
                    "paper_index": paper_idx,
                    "paper_id": paper_id,
                    "title": title,
                    "author": author,
                    "link": abs_link or pdf_link,
                    "heading": ch["heading"],
                    "text": ch["text"],
                    "source": "abstract" if ch["heading"] == "Abstract" else source_kind,
                    "paper_rerank_score": hit.get("rerank_score"),
                }
            )

    if not all_chunks:
        return []

    # Step 1: Fast lexical pre-filter to top `prefilter_k` chunks
    lex_scores = _lexical_score_chunks(query, all_chunks)
    for ch, ls in zip(all_chunks, lex_scores):
        ch["lexical_score"] = round(float(ls), 4)

    ranked_lex = sorted(all_chunks, key=lambda c: c["lexical_score"], reverse=True)
    # Guarantee at least 1 best chunk per paper in the prefiltered pool
    candidates: List[Dict] = []
    seen_ids = set()
    for paper_idx in range(1, len(selected_hits) + 1):
        for ch in ranked_lex:
            if ch["paper_index"] == paper_idx:
                candidates.append(ch)
                seen_ids.add(id(ch))
                break
    for ch in ranked_lex:
        if len(candidates) >= prefilter_k:
            break
        if id(ch) not in seen_ids:
            candidates.append(ch)
            seen_ids.add(id(ch))

    # Step 2: Cross-Encoder passage rerank (reusing already-loaded reranker)
    if reranker is not None and candidates:
        pairs = [(query, f"{c['title']} ({c['heading']}): {c['text']}") for c in candidates]
        ce_scores = reranker.score_pairs(pairs)
        for ch, score in zip(candidates, ce_scores):
            ch["passage_score"] = round(float(score), 4)
        candidates.sort(key=lambda c: c["passage_score"], reverse=True)
    else:
        for ch in candidates:
            ch["passage_score"] = ch["lexical_score"]

    # Step 3: Select top `max_passages` with per-paper diversity cap (`max_per_paper`)
    final_passages: List[Dict] = []
    per_paper_counts: Dict[int, int] = {}
    for ch in candidates:
        p_idx = ch["paper_index"]
        if per_paper_counts.get(p_idx, 0) >= max_per_paper:
            continue
        per_paper_counts[p_idx] = per_paper_counts.get(p_idx, 0) + 1
        final_passages.append(ch)
        if len(final_passages) >= max_passages:
            break

    return final_passages
