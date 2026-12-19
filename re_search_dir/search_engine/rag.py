"""
Grounded RAG Q&A synthesis with full-text passage extraction, inline arXiv
citations [1], [2], explicit refusal when retrieved context is insufficient,
and automated faithfulness checking.

Supports:
- OpenAI-compatible API (OPENAI_API_KEY)
- Google Gemini API (GEMINI_API_KEY)
- Local Ollama (OLLAMA_BASE_URL)
- Zero-dependency extractive grounded synthesis fallback (always works offline)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import re
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from dotenv import load_dotenv
import requests

from .passage_extractor import extract_relevant_passages

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

logger = logging.getLogger(__name__)

REFUSAL_MESSAGE = (
    "Insufficient evidence in the retrieved CS arXiv papers to answer this query reliably. "
    "Try broadening your search terms or switching to Hybrid retrieval."
)

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
    "and", "or", "not", "this", "that", "these", "those", "it", "its",
    "we", "our", "they", "their", "what", "how", "why", "which", "who",
    "when", "where", "can", "could", "would", "should", "do", "does", "did",
    "about", "into", "using", "used", "use", "paper", "papers", "study",
}


def _tokenize(text: str) -> set[str]:
    return {
        t for t in re.findall(r"[a-z0-9]+", text.lower())
        if len(t) > 2 and t not in _STOPWORDS
    }


def _split_sentences(text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text.replace("-\n", "")).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [p.strip() for p in parts if len(p.strip()) > 25]


def compute_faithfulness(
    answer: str,
    contexts: List[Dict],
    embedding_model=None,
) -> Dict[str, float | int | str]:
    """
    Evaluate faithfulness / groundedness of a cited answer against its retrieved contexts:
    - citation_precision: fraction of inline [i] citations pointing to valid paper indices
    - sentence_grounded_ratio: fraction of sentences grounded in their cited passages
      (uses semantic cosine similarity via SPECTER2 when `embedding_model` is provided,
       falling back to lexical token overlap otherwise)
    - faithfulness_score: combined [0, 1] score
    """
    if not answer or not answer.strip():
        return {
            "faithfulness_score": 0.0,
            "citation_precision": 0.0,
            "sentence_grounded_ratio": 0.0,
            "valid_citations": 0,
            "method": "semantic" if embedding_model is not None else "lexical",
        }

    if answer.strip().startswith("Insufficient evidence"):
        return {
            "faithfulness_score": 1.0,
            "citation_precision": 1.0,
            "sentence_grounded_ratio": 1.0,
            "valid_citations": 0,
            "method": "refusal",
        }

    num_ctx = len(contexts)
    ctx_texts = [
        f"{c.get('title', '')}. {c.get('abstract', '')} {c.get('passage_text', '')}".strip()
        for c in contexts
    ]
    ctx_tokens = [_tokenize(t) for t in ctx_texts]

    all_cites = [int(m) for m in re.findall(r"\[(\d+)\]", answer)]
    valid_cites = [c for c in all_cites if 1 <= c <= num_ctx]
    citation_precision = (len(valid_cites) / len(all_cites)) if all_cites else 0.0

    sentences = _split_sentences(answer)
    if not sentences:
        return {
            "faithfulness_score": round(citation_precision, 4),
            "citation_precision": round(citation_precision, 4),
            "sentence_grounded_ratio": 0.0,
            "valid_citations": len(valid_cites),
            "method": "semantic" if embedding_model is not None else "lexical",
        }

    # Semantic grounding path (preferred): encode sentences & contexts once in batch
    use_semantic = embedding_model is not None and len(ctx_texts) > 0
    sent_vecs = None
    ctx_vecs = None
    if use_semantic:
        try:
            clean_sents = [re.sub(r"\[\d+\]", "", s).strip() for s in sentences]
            all_vecs = embedding_model.encode(
                clean_sents + [t[:2000] for t in ctx_texts],
                convert_to_tensor=False,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            all_vecs = np.asarray(all_vecs, dtype=np.float32)
            sent_vecs = all_vecs[: len(sentences)]
            ctx_vecs = all_vecs[len(sentences) :]
        except Exception as exc:
            logger.debug(f"Semantic faithfulness encoding failed ({exc}); falling back to lexical.")
            use_semantic = False

    grounded = 0
    sem_sims: List[float] = []
    for s_idx, sent in enumerate(sentences):
        sent_cites = [int(m) for m in re.findall(r"\[(\d+)\]", sent) if 1 <= int(m) <= num_ctx]
        clean_sent = re.sub(r"\[\d+\]", "", sent)
        sent_toks = _tokenize(clean_sent)
        if not sent_toks:
            grounded += 1
            continue

        # Lexical check
        target_pool = set()
        for c_idx in (sent_cites or range(1, num_ctx + 1)):
            target_pool |= ctx_tokens[c_idx - 1]
        lex_overlap = len(sent_toks & target_pool) / max(len(sent_toks), 1)

        if use_semantic and sent_vecs is not None and ctx_vecs is not None:
            target_indices = [c_idx - 1 for c_idx in sent_cites] if sent_cites else list(range(num_ctx))
            sim = max(float(np.dot(sent_vecs[s_idx], ctx_vecs[ci])) for ci in target_indices)
            sem_sims.append(sim)
            # Grounded if semantically supported (>= 0.65 cosine) OR lexically supported (>= 0.35)
            if bool(sent_cites) and (sim >= 0.65 or lex_overlap >= 0.35):
                grounded += 1
        else:
            if bool(sent_cites) and lex_overlap >= 0.35:
                grounded += 1

    sent_ratio = grounded / len(sentences)
    score = 0.4 * citation_precision + 0.6 * sent_ratio
    out: Dict[str, float | int | str] = {
        "faithfulness_score": round(score, 4),
        "citation_precision": round(citation_precision, 4),
        "sentence_grounded_ratio": round(sent_ratio, 4),
        "valid_citations": len(valid_cites),
        "method": "semantic" if use_semantic else "lexical",
    }
    if sem_sims:
        out["avg_semantic_similarity"] = round(float(np.mean(sem_sims)), 4)
    return out


class GroundedRAGSynthesizer:
    """
    Generates citation-grounded answers from extracted full-text passages of the
    top-K retrieved arXiv papers, with explicit refusal when context is insufficient.
    """

    def __init__(
        self,
        provider: Optional[str] = None,
        min_overlap: float = 0.25,
        min_rerank_logit: float = -3.0,
    ):
        self.provider = (provider or os.getenv("LLM_PROVIDER", "")).strip().lower()
        self.min_overlap = min_overlap
        self.min_rerank_logit = min_rerank_logit

        if not self.provider:
            if os.getenv("OPENAI_API_KEY"):
                self.provider = "openai"
            elif os.getenv("GEMINI_API_KEY"):
                self.provider = "gemini"
            elif os.getenv("OLLAMA_BASE_URL"):
                self.provider = "ollama"
            else:
                self.provider = "extractive"

    def _should_refuse(
        self,
        query: str,
        contexts: List[Dict],
        passages: Optional[List[Dict]] = None,
    ) -> Tuple[bool, float]:
        if not contexts:
            return True, 0.0

        q_tokens = _tokenize(query)
        if not q_tokens:
            return False, 1.0

        best_overlap = 0.0
        for ctx in contexts:
            doc_tokens = _tokenize(
                f"{ctx.get('title', '')} {ctx.get('abstract', '')} {ctx.get('passage_text', '')}"
            )
            overlap = len(q_tokens & doc_tokens) / max(len(q_tokens), 1)
            if overlap > best_overlap:
                best_overlap = overlap

        # Check calibrated Cross-Encoder relevance logit (use best of passage or paper score)
        candidate_logits: List[float] = []
        if contexts[0].get("rerank_score") is not None:
            candidate_logits.append(float(contexts[0]["rerank_score"]))
        if passages:
            for p in passages:
                if p.get("passage_score") is not None and p.get("paper_rerank_score") is not None:
                    candidate_logits.append(float(p["passage_score"]))

        if candidate_logits and max(candidate_logits) < self.min_rerank_logit:
            return True, best_overlap

        return best_overlap < self.min_overlap, best_overlap

    def _build_prompt(
        self,
        query: str,
        contexts: List[Dict],
        passages: Optional[List[Dict]] = None,
    ) -> str:
        if passages:
            blocks = []
            for p in passages:
                blocks.append(
                    f"[{p['paper_index']}] Paper: {p['title']} (arXiv:{p['paper_id']})\n"
                    f"Section: {p['heading']} (source: {p['source']})\n"
                    f"Passage: {p['text']}"
                )
            context_str = "\n\n".join(blocks)
            source_desc = "extracted full-text passages from CS arXiv papers"
        else:
            blocks = []
            for i, ctx in enumerate(contexts, start=1):
                blocks.append(
                    f"[{i}] Title: {ctx.get('title', 'N/A')}\n"
                    f"Authors: {ctx.get('author', 'N/A')}\n"
                    f"arXiv ID: {ctx.get('id', 'N/A')}\n"
                    f"Abstract: {ctx.get('abstract', '').strip()[:1000]}"
                )
            context_str = "\n\n".join(blocks)
            source_desc = "CS arXiv paper abstracts"

        return (
            f"You are a knowledgeable CS research assistant. Synthesize a clear, direct, and helpful "
            f"answer to the user's question based on the {source_desc} below.\n"
            "Guidelines:\n"
            "1. Explain the core concepts, methods, trade-offs, or results clearly in your own words (do NOT copy-paste raw PDF headings or fragmented lines).\n"
            "2. Support key technical claims with inline bracket citations like [1] or [2] matching the source numbers.\n"
            "3. Stay faithful to the evidence — do not invent numbers, benchmarks, or papers not in the sources.\n"
            "4. Only if the sources are completely unrelated to the question, reply:\n"
            f"   \"{REFUSAL_MESSAGE}\"\n"
            "5. Keep the response concise and well-structured (4-6 sentences).\n\n"
            f"Question: {query}\n\n"
            f"Sources:\n{context_str}\n\nAnswer:"
        )

    def _call_openai(self, prompt: str) -> str:
        api_key = os.getenv("OPENAI_API_KEY", "")
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 500,
            },
            timeout=25,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def _call_gemini(self, prompt: str) -> Tuple[str, str]:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        primary = os.getenv("GEMINI_MODEL", "gemini-flash-latest").strip()
        fallback_models = [
            primary,
            "gemini-3.1-flash-lite-preview",
            "gemini-3.5-flash-lite",
            "gemini-3-flash-preview",
        ]
        # Deduplicate while preserving order
        models_to_try = list(dict.fromkeys(m for m in fallback_models if m))
        last_err: Optional[Exception] = None

        for model in models_to_try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            try:
                resp = requests.post(
                    url,
                    headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024},
                    },
                    timeout=30,
                )
                if resp.status_code in (429, 500, 502, 503, 504):
                    logger.warning(f"Gemini model '{model}' returned HTTP {resp.status_code}; trying next fallback.")
                    last_err = requests.HTTPError(f"HTTP {resp.status_code} on {model}", response=resp)
                    continue
                resp.raise_for_status()
                text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                return text, f"gemini ({model})"
            except requests.Timeout as exc:
                logger.warning(f"Gemini model '{model}' timed out; trying next fallback.")
                last_err = exc
                continue
            except Exception as exc:
                last_err = exc
                break

        raise last_err or RuntimeError("All Gemini models failed")

    def _call_ollama(self, prompt: str) -> str:
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        model = os.getenv("OLLAMA_MODEL", "llama3.2")
        resp = requests.post(
            f"{base_url}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0.1}},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()

    def _extractive_synthesize(
        self,
        query: str,
        contexts: List[Dict],
        passages: Optional[List[Dict]] = None,
        max_sentences: int = 4,
    ) -> str:
        """
        Deterministic, offline citation-grounded synthesis selecting the most relevant
        sentences from extracted passages (or abstracts).
        """
        q_tokens = _tokenize(query)
        scored_sentences: List[Tuple[float, int, str]] = []

        if passages:
            source_items = [(p["paper_index"], p["text"]) for p in passages]
        else:
            source_items = [(idx, ctx.get("abstract", "")) for idx, ctx in enumerate(contexts, start=1)]

        for doc_idx, text in source_items:
            for pos, sent in enumerate(_split_sentences(text)):
                # Skip noisy ALL-CAPS PDF section headers
                alpha = [c for c in sent if c.isalpha()]
                if alpha and sum(1 for c in alpha if c.isupper()) / len(alpha) > 0.65:
                    continue
                s_tokens = _tokenize(sent)
                if len(s_tokens) < 4:
                    continue
                overlap = len(q_tokens & s_tokens) / max(len(q_tokens), 1)
                rank_bonus = 0.15 / doc_idx
                pos_bonus = 0.04 if pos < 2 else 0.0
                scored_sentences.append((overlap + rank_bonus + pos_bonus, doc_idx, sent))

        if not scored_sentences:
            return REFUSAL_MESSAGE

        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        chosen: List[Tuple[int, str]] = []
        per_doc_count: Dict[int, int] = {}
        seen_normalized = set()

        for _, doc_idx, sent in scored_sentences:
            norm = re.sub(r"\W+", " ", sent.lower()).strip()
            if norm in seen_normalized:
                continue
            if per_doc_count.get(doc_idx, 0) >= 2:
                continue
            seen_normalized.add(norm)
            per_doc_count[doc_idx] = per_doc_count.get(doc_idx, 0) + 1
            chosen.append((doc_idx, f"{sent.rstrip('.')} [{doc_idx}]."))
            if len(chosen) >= max_sentences:
                break

        return " ".join(text for _, text in chosen)

    def synthesize(
        self,
        query: str,
        hits: List[Dict],
        top_k: int = 5,
        reranker=None,
        embedding_model=None,
        use_fulltext: bool = True,
        allow_ar5iv: bool = True,
    ) -> Dict:
        """
        Synthesize a grounded answer with inline citations from top-K hits
        (using hierarchical full-text passage extraction when enabled).
        """
        contexts = []
        for hit in hits[:top_k]:
            src = hit.get("_source", {})
            pdf_link = src.get("link", "")
            abs_link = pdf_link.replace("pdf", "abs") if pdf_link else ""
            contexts.append(
                {
                    "id": src.get("id", hit.get("_id", "")),
                    "title": src.get("title", "N/A"),
                    "author": src.get("author", "N/A"),
                    "abstract": src.get("abstract", ""),
                    "passage_text": "",
                    "link": abs_link or pdf_link,
                    "rerank_score": hit.get("rerank_score"),
                }
            )

        # Quick pre-check: if paper-level reranker already strongly rejects all hits,
        # skip full-text disk/network I/O entirely!
        if contexts and contexts[0].get("rerank_score") is not None and float(contexts[0]["rerank_score"]) < -6.0:
            return {
                "answer": REFUSAL_MESSAGE,
                "refused": True,
                "provider": self.provider,
                "citations": [],
                "passages": [],
                "passage_extract_ms": 0.0,
                "faithfulness": compute_faithfulness(REFUSAL_MESSAGE, contexts),
                "context_overlap": 0.0,
            }

        passages: List[Dict] = []
        passage_extract_ms = 0.0
        if use_fulltext and hits:
            t_ext = time.perf_counter()
            passages = extract_relevant_passages(
                query=query,
                hits=hits,
                reranker=reranker,
                top_papers=top_k,
                max_passages=7,
                max_per_paper=2,
                allow_ar5iv=allow_ar5iv,
            )
            passage_extract_ms = round((time.perf_counter() - t_ext) * 1000.0, 2)

            # Attach extracted passage text to each paper's context for faithfulness & overlap
            for p in passages:
                idx = p["paper_index"] - 1
                if 0 <= idx < len(contexts):
                    contexts[idx]["passage_text"] += " " + p["text"]

        refused, overlap = self._should_refuse(query, contexts, passages=passages)
        if refused:
            return {
                "answer": REFUSAL_MESSAGE,
                "refused": True,
                "provider": self.provider,
                "citations": [],
                "passages": [],
                "passage_extract_ms": passage_extract_ms,
                "faithfulness": compute_faithfulness(REFUSAL_MESSAGE, contexts),
                "context_overlap": round(overlap, 4),
            }

        used_provider = self.provider
        prompt = self._build_prompt(query, contexts, passages=passages if passages else None)

        try:
            if self.provider == "openai":
                answer = self._call_openai(prompt)
            elif self.provider == "gemini":
                answer, used_provider = self._call_gemini(prompt)
            elif self.provider == "ollama":
                answer = self._call_ollama(prompt)
            else:
                answer = self._extractive_synthesize(query, contexts, passages=passages if passages else None)
        except Exception as e:
            logger.warning(f"LLM provider '{self.provider}' failed ({e}); falling back to extractive synthesis.")
            used_provider = "extractive-fallback"
            answer = self._extractive_synthesize(query, contexts, passages=passages if passages else None)

        is_refusal = answer.strip().lower().startswith("insufficient evidence")
        citations = [
            {"index": i, "id": c["id"], "title": c["title"], "link": c["link"]}
            for i, c in enumerate(contexts, start=1)
        ]
        ui_passages = [] if is_refusal else [
            {
                "paper_index": p["paper_index"],
                "paper_id": p["paper_id"],
                "title": p["title"],
                "heading": p["heading"],
                "source": p["source"],
                "passage_score": p.get("passage_score"),
                "text": p["text"],
                "link": p["link"],
            }
            for p in passages
        ]
        return {
            "answer": answer,
            "refused": is_refusal,
            "provider": used_provider,
            "citations": [] if is_refusal else citations,
            "passages": ui_passages,
            "passage_extract_ms": passage_extract_ms,
            "faithfulness": compute_faithfulness(answer, contexts, embedding_model=embedding_model),
            "context_overlap": round(overlap, 4),
        }
