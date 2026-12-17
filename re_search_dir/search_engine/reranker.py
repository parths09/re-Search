"""
Two-stage reranking utilities:
- Reciprocal Rank Fusion (RRF) for combining lexical (BM25) and dense (kNN) rankings
- Cross-Encoder reranking (PyTorch or ONNX Runtime FP32 / INT8)
- Score-normalized Maximum Marginal Relevance (MMR) for result diversity
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    ranked_lists: Dict[str, List[Dict]],
    k: int = 60,
    top_n: int = 50,
    weights: Optional[Dict[str, float]] = None,
) -> List[Dict]:
    """
    Fuse multiple ranked hit lists using Reciprocal Rank Fusion (RRF):
        score(d) = sum_i w_i / (k + rank_i(d))

    Each hit is expected to be an Elasticsearch hit dict with '_id' and '_source'.
    Returns a new list of hit dicts annotated with 'rrf_score' and per-source ranks.
    """
    if not ranked_lists:
        return []

    weights = weights or {}
    fused_scores: Dict[str, float] = {}
    hit_store: Dict[str, Dict] = {}
    source_ranks: Dict[str, Dict[str, int]] = {}

    for source_name, hits in ranked_lists.items():
        w = float(weights.get(source_name, 1.0))
        for rank, hit in enumerate(hits, start=1):
            doc_id = str(hit.get("_id") or hit.get("_source", {}).get("id", ""))
            if not doc_id:
                continue

            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + w / (k + rank)
            source_ranks.setdefault(doc_id, {})[source_name] = rank

            # Prefer the hit that has highlight snippets (typically BM25)
            if doc_id not in hit_store:
                hit_store[doc_id] = dict(hit)
            elif "highlight" not in hit_store[doc_id] and "highlight" in hit:
                merged = dict(hit_store[doc_id])
                merged["highlight"] = hit["highlight"]
                hit_store[doc_id] = merged

    sorted_ids = sorted(fused_scores.keys(), key=lambda d: fused_scores[d], reverse=True)[:top_n]
    fused_hits: List[Dict] = []
    for doc_id in sorted_ids:
        entry = dict(hit_store[doc_id])
        entry["_score"] = float(fused_scores[doc_id])
        entry["rrf_score"] = float(fused_scores[doc_id])
        entry["source_ranks"] = source_ranks.get(doc_id, {})
        fused_hits.append(entry)

    return fused_hits


class CrossEncoderReranker:
    """
    Cross-encoder reranker supporting PyTorch (CPU/CUDA) and ONNX Runtime (FP32 / INT8).
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: Optional[str] = None,
        use_onnx: bool = False,
        onnx_model_path: Optional[str] = None,
    ):
        self.model_name = model_name
        self.use_onnx = use_onnx
        self.onnx_model_path = onnx_model_path
        self._model = None
        self._tokenizer = None
        self._ort_session = None

        if device is None:
            import torch

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        if self.use_onnx and self.onnx_model_path and Path(self.onnx_model_path).exists():
            self._load_onnx(self.onnx_model_path)
        else:
            self._load_pytorch()

    def _load_pytorch(self):
        from sentence_transformers import CrossEncoder

        logger.info(f"Loading CrossEncoder (PyTorch/{self.device}): {self.model_name}")
        self._model = CrossEncoder(self.model_name, device=self.device, max_length=512)
        self.backend = f"pytorch-{self.device}"

    def _load_onnx(self, onnx_path: str):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        logger.info(f"Loading CrossEncoder (ONNX Runtime): {onnx_path}")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ["CPUExecutionProvider"]
        self._ort_session = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=providers)
        self.backend = f"onnx-{Path(onnx_path).stem}"

    @staticmethod
    def export_onnx(
        model_name: str,
        output_dir: str,
        quantize_int8: bool = True,
    ) -> Tuple[str, Optional[str]]:
        """
        Export a HuggingFace CrossEncoder to ONNX FP32 and optionally dynamically quantized INT8.
        Returns (fp32_path, int8_path_or_none).
        """
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        safe_name = model_name.replace("/", "_")
        fp32_path = out / f"{safe_name}_fp32.onnx"
        int8_path = out / f"{safe_name}_int8.onnx"

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model.eval()

        dummy = tokenizer(
            ["transformer attention mechanism"],
            ["Attention is all you need for sequence transduction models."],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )

        input_names = ["input_ids", "attention_mask"]
        inputs = (dummy["input_ids"], dummy["attention_mask"])
        dynamic_axes = {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        }
        if "token_type_ids" in dummy:
            input_names.append("token_type_ids")
            inputs = (*inputs, dummy["token_type_ids"])
            dynamic_axes["token_type_ids"] = {0: "batch", 1: "seq"}

        if not fp32_path.exists():
            logger.info(f"Exporting ONNX FP32 model to {fp32_path}...")
            torch.onnx.export(
                model,
                inputs,
                str(fp32_path),
                input_names=input_names,
                output_names=["logits"],
                dynamic_axes=dynamic_axes,
                opset_version=14,
                do_constant_folding=True,
            )

        quantized_out: Optional[str] = None
        if quantize_int8:
            if not int8_path.exists():
                from onnxruntime.quantization import QuantType, quantize_dynamic

                logger.info(f"Quantizing ONNX model to INT8 at {int8_path}...")
                quantize_dynamic(
                    model_input=str(fp32_path),
                    model_output=str(int8_path),
                    weight_type=QuantType.QInt8,
                )
            quantized_out = str(int8_path)

        return str(fp32_path), quantized_out

    def score_pairs(self, pairs: Sequence[Tuple[str, str]], batch_size: int = 32) -> np.ndarray:
        if not pairs:
            return np.array([], dtype=np.float32)

        if self._ort_session is not None and self._tokenizer is not None:
            all_scores: List[np.ndarray] = []
            ort_inputs_expected = {inp.name for inp in self._ort_session.get_inputs()}
            for start in range(0, len(pairs), batch_size):
                batch = pairs[start : start + batch_size]
                queries = [p[0] for p in batch]
                docs = [p[1] for p in batch]
                encoded = self._tokenizer(
                    queries,
                    docs,
                    padding=True,
                    truncation=True,
                    max_length=384,
                    return_tensors="np",
                )
                ort_feed = {
                    k: v.astype(np.int64)
                    for k, v in encoded.items()
                    if k in ort_inputs_expected
                }
                logits = self._ort_session.run(None, ort_feed)[0]
                scores = logits.squeeze(-1) if logits.ndim > 1 else logits
                all_scores.append(np.atleast_1d(scores).astype(np.float32))
            return np.concatenate(all_scores)

        scores = self._model.predict(list(pairs), batch_size=batch_size, show_progress_bar=False)
        return np.asarray(scores, dtype=np.float32)

    def rerank(
        self,
        query: str,
        hits: List[Dict],
        top_k: int = 10,
        max_candidates: int = 30,
    ) -> List[Dict]:
        if not hits:
            return []

        candidates = hits[:max_candidates]
        pairs = []
        for hit in candidates:
            src = hit.get("_source", {})
            title = src.get("title", "")
            abstract = src.get("abstract", "")
            text = f"{title}. {abstract[:900]}".strip()
            pairs.append((query, text))

        scores = self.score_pairs(pairs)
        reranked = []
        for hit, score in zip(candidates, scores):
            item = dict(hit)
            item["rerank_score"] = float(score)
            item["_score"] = float(score)
            reranked.append(item)

        reranked.sort(key=lambda h: h["rerank_score"], reverse=True)
        return reranked[:top_k]


def mmr_rerank(
    results: List[Dict],
    doc_similarity=None,
    lambda_param: float = 0.8,
    top_k: Optional[int] = None,
) -> List[Dict]:
    """
    Re-rank search results using Maximum Marginal Relevance (MMR) with properly
    min-max normalized relevance scores in [0, 1].
    """
    if len(results) <= 1:
        return list(results)

    k = top_k if top_k is not None else len(results)
    k = min(k, len(results))

    raw_scores = np.array([float(hit.get("_score", 0.0)) for hit in results], dtype=np.float64)
    min_s, max_s = raw_scores.min(), raw_scores.max()
    if max_s > min_s:
        relevance_scores = (raw_scores - min_s) / (max_s - min_s)
    else:
        relevance_scores = np.ones_like(raw_scores)

    selected_indices: List[int] = []
    candidate_indices = list(range(len(results)))

    first_idx = int(np.argmax(relevance_scores))
    selected_indices.append(first_idx)
    candidate_indices.remove(first_idx)

    has_sim = doc_similarity is not None
    sim_index = set(doc_similarity.index) if has_sim else set()
    sim_cols = set(doc_similarity.columns) if has_sim else set()

    while len(selected_indices) < k and candidate_indices:
        best_score = -float("inf")
        best_idx = candidate_indices[0]

        for idx in candidate_indices:
            doc_id_1 = str(results[idx].get("_id", ""))
            sim_to_selected = 0.0

            if has_sim and doc_id_1 in sim_index:
                sims = []
                for sel_idx in selected_indices:
                    doc_id_2 = str(results[sel_idx].get("_id", ""))
                    if doc_id_2 in sim_cols:
                        try:
                            val = float(doc_similarity.loc[doc_id_1, doc_id_2])
                            if np.isfinite(val):
                                sims.append(val)
                        except Exception:
                            pass
                if sims:
                    sim_to_selected = max(sims)

            mmr_score = lambda_param * relevance_scores[idx] - (1.0 - lambda_param) * sim_to_selected
            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx

        selected_indices.append(best_idx)
        candidate_indices.remove(best_idx)

    return [results[i] for i in selected_indices]
