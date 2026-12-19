"""
High-level search orchestration service for re-Search.

Lazily initializes Elasticsearch, embedding model, Cross-Encoder reranker,
grounded RAG synthesizer, and optional MMR similarity matrices so importing
this module never triggers network calls or heavy model loads.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd

from .es_model import docSearchModel
from .rag import GroundedRAGSynthesizer
from .reranker import CrossEncoderReranker, mmr_rerank

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

VALID_METHODS = ("simple", "field", "boolean")
VALID_MODELS = ("tf-idf", "bm25", "dense", "hybrid")
VALID_EXPANSIONS = ("none", "synonyms", "embedding")


class SearchService:
    def __init__(self):
        self._es_model: Optional[docSearchModel] = None
        self._reranker: Optional[CrossEncoderReranker] = None
        self._rag: Optional[GroundedRAGSynthesizer] = None
        self._sim_tfidf: Optional[pd.DataFrame] = None
        self._sim_bm25: Optional[pd.DataFrame] = None
        self._sim_loaded = False

    @property
    def es_model(self) -> docSearchModel:
        if self._es_model is None:
            self._es_model = docSearchModel()
        return self._es_model

    @property
    def reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:
            model_name = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
            use_onnx = os.getenv("USE_ONNX_RERANKER", "false").lower() in ("1", "true", "yes")
            onnx_path = os.getenv("ONNX_RERANKER_PATH")
            if use_onnx and not onnx_path:
                safe = model_name.replace("/", "_")
                candidate = PROJECT_ROOT / "embeddings" / f"{safe}_int8.onnx"
                if candidate.exists():
                    onnx_path = str(candidate)
            self._reranker = CrossEncoderReranker(
                model_name=model_name,
                use_onnx=use_onnx,
                onnx_model_path=onnx_path,
            )
        return self._reranker

    @property
    def rag(self) -> GroundedRAGSynthesizer:
        if self._rag is None:
            self._rag = GroundedRAGSynthesizer()
        return self._rag

    def _load_similarity_matrices(self) -> None:
        if self._sim_loaded:
            return
        self._sim_loaded = True
        tfidf_path = PROJECT_ROOT / "doc_doc_tfidf.parquet"
        bm25_path = PROJECT_ROOT / "doc_doc_bm25.parquet"
        try:
            if tfidf_path.exists():
                self._sim_tfidf = pd.read_parquet(tfidf_path)
            if bm25_path.exists():
                self._sim_bm25 = pd.read_parquet(bm25_path)
        except Exception as e:
            logger.warning(f"Could not load MMR similarity matrices: {e}")

    def get_similarity_df(self, index_name: str) -> Optional[pd.DataFrame]:
        self._load_similarity_matrices()
        return self._sim_tfidf if index_name == "docstfidf" else self._sim_bm25

    def search(
        self,
        query: Union[str, List[str]],
        method: str = "simple",
        model: str = "hybrid",
        expansion: str = "none",
        num_results: int = 10,
        change: bool = True,
        rerank: bool = False,
        diversity: bool = False,
        candidate_k: int = 50,
        rrf_k: int = 60,
        ask_rag: bool = False,
    ) -> Dict:
        t_total = time.perf_counter()

        method = (method or "simple").lower()
        model = (model or "hybrid").lower()
        expansion = (expansion or "none").lower()

        if method not in VALID_METHODS:
            raise ValueError(f"{method} is not a valid method (expected one of {VALID_METHODS})")
        if model not in VALID_MODELS:
            raise ValueError(f"{model} is not a valid model (expected one of {VALID_MODELS})")
        if expansion not in VALID_EXPANSIONS:
            raise ValueError(f"{expansion} is not a valid expansion (expected one of {VALID_EXPANSIONS})")

        expansion_num = {"none": 0, "synonyms": 1, "embedding": 2}[expansion]
        index_name = "docstfidf" if model == "tf-idf" else "docsbm25"

        timings: Dict[str, float] = {}
        corrected_query: Union[str, List[str]] = query

        # 1. Optional spell correction (skip for pure dense/hybrid when query is long natural language)
        t_spell = time.perf_counter()
        if change:
            if method == "simple":
                assert isinstance(query, str)
                suggestion = self.es_model.suggest_correction(query, index_name)
                if suggestion and suggestion.strip().lower() != query.strip().lower():
                    corrected_query = suggestion
                    query = suggestion
                else:
                    change = False
            elif method == "boolean":
                assert isinstance(query, str)
                suggestion = query_corr_bool(query, index_name, self.es_model)
                if suggestion.strip().lower() != query.strip().lower():
                    corrected_query = suggestion
                    query = suggestion
                else:
                    change = False
            elif method == "field":
                assert isinstance(query, list)
                original = list(query)
                suggestion = query_corr_field(list(query), index_name, self.es_model)
                if suggestion != original:
                    corrected_query = suggestion
                    query = suggestion
                else:
                    change = False
        timings["spellcheck_ms"] = round((time.perf_counter() - t_spell) * 1000.0, 2)

        # 2. First-stage retrieval
        fetch_k = max(candidate_k if rerank else num_results, num_results)
        t_ret = time.perf_counter()

        if method == "simple":
            assert isinstance(query, str)
            if model == "tf-idf":
                results = self.es_model.query_data_tfidf(query, fetch_k, expansion=expansion_num)
            elif model == "bm25":
                results = self.es_model.query_data_bm25(query, fetch_k, expansion=expansion_num)
            elif model == "dense":
                results, d_times = self.es_model.query_data_dense(query, q_num=fetch_k, index_name="docsbm25")
                timings.update(d_times)
            else:  # hybrid
                results, h_times = self.es_model.query_data_hybrid(
                    query,
                    q_num=fetch_k,
                    candidate_k=max(candidate_k, fetch_k),
                    rrf_k=rrf_k,
                    expansion=expansion_num,
                    index_name="docsbm25",
                )
                timings.update(h_times)
        elif method == "boolean":
            assert isinstance(query, str)
            results = self.es_model.query_data_bool(query, model.upper(), fetch_k)
        else:  # field
            assert isinstance(query, list)
            title, author, body = query[0], query[1], query[2]
            results = self.es_model.query_data_field_search(
                title, body, author, model.upper(), fetch_k, expansion=expansion_num
            )

        timings["retrieval_ms"] = round((time.perf_counter() - t_ret) * 1000.0, 2)

        # 3. Optional Cross-Encoder second-stage reranking
        if rerank and results and method == "simple" and isinstance(query, str):
            t_rr = time.perf_counter()
            results = self.reranker.rerank(query, results, top_k=num_results, max_candidates=min(30, len(results)))
            timings["rerank_ms"] = round((time.perf_counter() - t_rr) * 1000.0, 2)
        else:
            results = results[:num_results]

        # 4. Optional normalized MMR diversity reranking
        if diversity and len(results) > 1:
            t_mmr = time.perf_counter()
            sim_df = self.get_similarity_df(index_name)
            results = mmr_rerank(results, doc_similarity=sim_df, lambda_param=0.8, top_k=num_results)
            timings["mmr_ms"] = round((time.perf_counter() - t_mmr) * 1000.0, 2)

        # 5. Optional Grounded RAG synthesis (with hierarchical full-text passage extraction)
        rag_output = None
        if ask_rag and isinstance(query, str):
            t_rag = time.perf_counter()
            rag_output = self.rag.synthesize(
                query,
                results,
                top_k=5,
                reranker=self.reranker if rerank else None,
                embedding_model=self.es_model.embedding_model,
                use_fulltext=True,
            )
            if rag_output and rag_output.get("passage_extract_ms"):
                timings["passage_ms"] = rag_output["passage_extract_ms"]
            timings["rag_ms"] = round((time.perf_counter() - t_rag) * 1000.0, 2)

        timings["total_ms"] = round((time.perf_counter() - t_total) * 1000.0, 2)

        return {
            "results": results,
            "change": change,
            "corrected_query": corrected_query,
            "timings_ms": timings,
            "rag": rag_output,
        }


_service: Optional[SearchService] = None


def get_search_service() -> SearchService:
    global _service
    if _service is None:
        _service = SearchService()
    return _service


def get_documents(
    query: Union[str, List[str]],
    method: str,
    model: str,
    expansion: str,
    num_results: int = 10,
    change: bool = True,
    rerank: bool = False,
    diversity: bool = False,
) -> Tuple[List[Dict], bool, Union[str, List[str]]]:
    """Backward-compatible wrapper returning (results, change, corrected_query)."""
    resp = get_search_service().search(
        query=query,
        method=method,
        model=model,
        expansion=expansion,
        num_results=num_results,
        change=change,
        rerank=rerank,
        diversity=diversity,
    )
    return resp["results"], resp["change"], resp["corrected_query"]


def get_suggestions(q: str, n: int = 5) -> list:
    return get_search_service().es_model.suggest_queries(q, n)


def query_corr_field(query: List[str], idx_name: str, es_model: Optional[docSearchModel] = None) -> List[str]:
    model = es_model or get_search_service().es_model
    out = list(query)
    if out[0]:
        out[0] = model.suggest_correction(out[0], index_name=idx_name)
    if out[2]:
        out[2] = model.suggest_correction(out[2], index_name=idx_name)
    return out


def query_corr_bool(query: str, idx_name: str, es_model: Optional[docSearchModel] = None) -> str:
    model = es_model or get_search_service().es_model
    spaced = query.replace("(", " ( ").replace(")", " ) ")
    tokens = [tok for tok in spaced.split() if tok]
    corrected = []
    for tok in tokens:
        if tok.upper() in ("AND", "OR", "NOT") or tok in ("(", ")"):
            corrected.append(tok)
        else:
            corrected.append(model.suggest_correction(tok, index_name=idx_name))
    return " ".join(corrected).replace("( ", "(").replace(" )", ")")
