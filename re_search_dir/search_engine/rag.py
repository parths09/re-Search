"""
Grounded RAG Q&A synthesis with inline arXiv citations [1], [2], explicit refusal
when retrieved context is insufficient, and automated faithfulness checking.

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
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
import requests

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


def compute_faithfulness(answer: str, contexts: List[Dict]) -> Dict[str, float | int | bool]:
    """
    Evaluate faithfulness / groundedness of a cited answer against its retrieved contexts:
    - citation_precision: fraction of inline [i] citations that point to valid context indices
    - sentence_grounded_ratio: fraction of non-trivial sentences supported by their cited context
    - faithfulness_score: combined [0, 1] score
    """
    if not answer or not answer.strip():
        return {"faithfulness_score": 0.0, "citation_precision": 0.0, "sentence_grounded_ratio": 0.0, "valid_citations": 0}

    if answer.strip().startswith("Insufficient evidence"):
        return {"faithfulness_score": 1.0, "citation_precision": 1.0, "sentence_grounded_ratio": 1.0, "valid_citations": 0}

    num_ctx = len(contexts)
    ctx_tokens = [
        _tokenize(f"{c.get('title', '')} {c.get('abstract', '')}")
        for c in contexts
    ]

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
        }

    grounded = 0
    for sent in sentences:
        sent_cites = [int(m) for m in re.findall(r"\[(\d+)\]", sent) if 1 <= int(m) <= num_ctx]
        sent_toks = _tokenize(re.sub(r"\[\d+\]", "", sent))
        if not sent_toks:
            grounded += 1
            continue

        target_pool = set()
        if sent_cites:
            for c_idx in sent_cites:
                target_pool |= ctx_tokens[c_idx - 1]
        else:
            for pool in ctx_tokens:
                target_pool |= pool

        overlap = len(sent_toks & target_pool) / max(len(sent_toks), 1)
        if overlap >= 0.35 and bool(sent_cites):
            grounded += 1

    sent_ratio = grounded / len(sentences)
    score = 0.4 * citation_precision + 0.6 * sent_ratio
    return {
        "faithfulness_score": round(score, 4),
        "citation_precision": round(citation_precision, 4),
        "sentence_grounded_ratio": round(sent_ratio, 4),
        "valid_citations": len(valid_cites),
    }


class GroundedRAGSynthesizer:
    """
    Generates citation-grounded answers from top-K retrieved arXiv papers with
    explicit refusal when retrieved context does not support the query.
    """

    def __init__(self, provider: Optional[str] = None, min_overlap: float = 0.25, min_rerank_logit: float = -3.0):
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

    def _should_refuse(self, query: str, contexts: List[Dict]) -> Tuple[bool, float]:
        if not contexts:
            return True, 0.0

        q_tokens = _tokenize(query)
        if not q_tokens:
            return False, 1.0

        best_overlap = 0.0
        for ctx in contexts:
            doc_tokens = _tokenize(f"{ctx.get('title', '')} {ctx.get('abstract', '')}")
            overlap = len(q_tokens & doc_tokens) / max(len(q_tokens), 1)
            if overlap > best_overlap:
                best_overlap = overlap

        # CrossEncoder ms-marco logits < -3.0 correspond to < 5% relevance probability
        top_rerank = contexts[0].get("rerank_score")
        if top_rerank is not None and float(top_rerank) < self.min_rerank_logit:
            return True, best_overlap

        return best_overlap < self.min_overlap, best_overlap

    def _build_prompt(self, query: str, contexts: List[Dict]) -> str:
        blocks = []
        for i, ctx in enumerate(contexts, start=1):
            blocks.append(
                f"[{i}] Title: {ctx.get('title', 'N/A')}\n"
                f"Authors: {ctx.get('author', 'N/A')}\n"
                f"arXiv ID: {ctx.get('id', 'N/A')}\n"
                f"Abstract: {ctx.get('abstract', '').strip()[:1000]}"
            )
        context_str = "\n\n".join(blocks)
        return (
            "You are a scientific research assistant. Answer the user's question ONLY using "
            "the provided CS arXiv paper abstracts below.\n"
            "Rules:\n"
            "1. Cite every claim with inline bracketed numbers like [1] or [2].\n"
            "2. Do NOT fabricate facts, numbers, or citations not present in the context.\n"
            "3. If the abstracts do not contain enough information to answer, reply exactly:\n"
            f"   \"{REFUSAL_MESSAGE}\"\n"
            "4. Keep the answer concise (3-5 sentences).\n\n"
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
                "max_tokens": 350,
            },
            timeout=25,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def _call_gemini(self, prompt: str) -> str:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        model = os.getenv("GEMINI_MODEL", "gemini-flash-latest").strip()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        resp = requests.post(
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.1, "maxOutputTokens": 1024},
            },
            timeout=25,
        )
        resp.raise_for_status()
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()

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

    def _extractive_synthesize(self, query: str, contexts: List[Dict], max_sentences: int = 4) -> str:
        """
        Deterministic, offline citation-grounded synthesis selecting the most relevant
        sentences from the top retrieved abstracts.
        """
        q_tokens = _tokenize(query)
        scored_sentences: List[Tuple[float, int, str]] = []

        for idx, ctx in enumerate(contexts, start=1):
            abstract = ctx.get("abstract", "")
            for pos, sent in enumerate(_split_sentences(abstract)):
                s_tokens = _tokenize(sent)
                if not s_tokens:
                    continue
                overlap = len(q_tokens & s_tokens) / max(len(q_tokens), 1)
                # Slight boost for earlier papers (higher retrieval rank) and lead sentences
                rank_bonus = 0.15 / idx
                pos_bonus = 0.05 if pos < 2 else 0.0
                score = overlap + rank_bonus + pos_bonus
                scored_sentences.append((score, idx, sent))

        if not scored_sentences:
            return REFUSAL_MESSAGE

        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        chosen: List[Tuple[int, str]] = []
        per_doc_count: Dict[int, int] = {}

        for score, doc_idx, sent in scored_sentences:
            if per_doc_count.get(doc_idx, 0) >= 2:
                continue
            per_doc_count[doc_idx] = per_doc_count.get(doc_idx, 0) + 1
            chosen.append((doc_idx, f"{sent.rstrip('.')} [{doc_idx}]."))
            if len(chosen) >= max_sentences:
                break

        return " ".join(text for _, text in chosen)

    def synthesize(self, query: str, hits: List[Dict], top_k: int = 5) -> Dict:
        """
        Synthesize a grounded answer with inline citations from top-K hits.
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
                    "link": abs_link or pdf_link,
                    "rerank_score": hit.get("rerank_score"),
                }
            )

        refused, overlap = self._should_refuse(query, contexts)
        if refused:
            return {
                "answer": REFUSAL_MESSAGE,
                "refused": True,
                "provider": self.provider,
                "citations": [],
                "faithfulness": compute_faithfulness(REFUSAL_MESSAGE, contexts),
                "context_overlap": round(overlap, 4),
            }

        used_provider = self.provider
        answer = ""
        prompt = self._build_prompt(query, contexts)

        try:
            if self.provider == "openai":
                answer = self._call_openai(prompt)
            elif self.provider == "gemini":
                answer = self._call_gemini(prompt)
            elif self.provider == "ollama":
                answer = self._call_ollama(prompt)
            else:
                answer = self._extractive_synthesize(query, contexts)
        except Exception as e:
            logger.warning(f"LLM provider '{self.provider}' failed ({e}); falling back to extractive synthesis.")
            used_provider = "extractive-fallback"
            answer = self._extractive_synthesize(query, contexts)

        is_refusal = answer.strip().lower().startswith("insufficient evidence")
        citations = [
            {"index": i, "id": c["id"], "title": c["title"], "link": c["link"]}
            for i, c in enumerate(contexts, start=1)
        ]
        return {
            "answer": answer,
            "refused": is_refusal,
            "provider": used_provider,
            "citations": [] if is_refusal else citations,
            "faithfulness": compute_faithfulness(answer, contexts),
            "context_overlap": round(overlap, 4),
        }
