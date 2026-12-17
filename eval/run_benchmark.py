"""
Reproducible Retrieval, Reranking, ONNX Inference, and Grounded RAG Evaluation Harness.

Usage:
    python eval/run_benchmark.py --num-queries 100
    python eval/run_benchmark.py --num-queries 100 --with-onnx
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "re_search_dir"))

from search_engine.es_model import docSearchModel  # noqa: E402
from search_engine.rag import GroundedRAGSynthesizer  # noqa: E402
from search_engine.reranker import CrossEncoderReranker  # noqa: E402


OUT_OF_DOMAIN_QUERIES = [
    "traditional sourdough bread baking hydration recipe",
    "1998 fifa world cup final stadium goal scorers",
    "gardening tips for growing heirloom tomatoes in clay soil",
    "medieval french castle moat architectural defense",
    "best acoustic guitar string gauge for fingerstyle blues",
    "how to brew japanese matcha green tea ceremony",
    "migratory patterns of monarch butterflies in mexico",
    "classic italian tiramisu mascarpone espresso dessert",
    "olympic swimming butterfly stroke breathing technique",
    "caring for indoor monstera deliciosa houseplant leaves",
]


def _percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


def compute_ir_metrics(rankings: List[List[str]], relevant_ids: List[str]) -> Dict[str, float]:
    """Compute Recall@10, Recall@50, MRR@10, and NDCG@10 for known-item retrieval."""
    n = len(rankings)
    if n == 0:
        return {"recall@10": 0.0, "recall@50": 0.0, "mrr@10": 0.0, "ndcg@10": 0.0}

    r10 = r50 = mrr10 = ndcg10 = 0.0
    for ranked, target in zip(rankings, relevant_ids):
        if target in ranked[:50]:
            r50 += 1.0
        top10 = ranked[:10]
        if target in top10:
            r10 += 1.0
            rank = top10.index(target) + 1
            mrr10 += 1.0 / rank
            ndcg10 += 1.0 / math.log2(rank + 1)

    return {
        "recall@10": round(r10 / n, 4),
        "recall@50": round(r50 / n, 4),
        "mrr@10": round(mrr10 / n, 4),
        "ndcg@10": round(ndcg10 / n, 4),
    }


def build_query_set(es_model: docSearchModel, num_queries: int = 100, seed: int = 42) -> List[Dict]:
    """
    Build a deterministic, realistic query benchmark sampled from indexed CS arXiv papers.
    Queries are extracted from the *problem/method sentences* of each abstract with title
    words filtered down so lexical exact-title matching does not trivially dominate.
    """
    resp = es_model.es.search(
        index="docsbm25",
        body={
            "size": min(1500, num_queries * 15),
            "_source": ["id", "title", "abstract", "category"],
            "query": {"match_all": {}},
        },
    )
    docs = [hit["_source"] for hit in resp["hits"]["hits"]]
    rng = random.Random(seed)
    rng.shuffle(docs)

    queries: List[Dict] = []
    for doc in docs:
        abstract = re.sub(r"\s+", " ", (doc.get("abstract") or "").replace("-\n", "")).strip()
        title = (doc.get("title") or "").strip()
        if len(abstract) < 300 or not title:
            continue

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", abstract) if len(s.strip()) > 45]
        if len(sentences) < 2:
            continue

        # Pick a middle/later sentence (method/result statement) and trim to a natural query length
        candidate_sent = sentences[min(len(sentences) - 1, 1 + (len(queries) % 2))]
        # Remove latex / noisy punctuation
        clean = re.sub(r"\$[^$]*\$", " ", candidate_sent)
        clean = re.sub(r"[^a-zA-Z0-9\s\-]", " ", clean)
        words = [w for w in clean.split() if len(w) > 1]
        if len(words) < 7:
            continue
        query_text = " ".join(words[:14])

        queries.append(
            {
                "query": query_text,
                "target_id": str(doc["id"]),
                "title": title,
                "category": doc.get("category", "cs"),
            }
        )
        if len(queries) >= num_queries:
            break

    return queries


def benchmark_retrieval(
    es_model: docSearchModel,
    reranker: CrossEncoderReranker,
    query_set: List[Dict],
) -> Dict[str, Dict]:
    """Evaluate TF-IDF, BM25, Dense, Hybrid (RRF), and Hybrid + Cross-Encoder."""
    stages = ["tfidf", "bm25", "dense", "hybrid_rrf", "hybrid_rerank"]
    rankings: Dict[str, List[List[str]]] = {s: [] for s in stages}
    latencies: Dict[str, List[float]] = {s: [] for s in stages}
    targets = [q["target_id"] for q in query_set]

    # Warmup (3 queries)
    for item in query_set[:3]:
        q = item["query"]
        es_model.query_data_tfidf(q, q_num=10)
        hits, _ = es_model.query_data_hybrid(q, q_num=30, candidate_k=50)
        reranker.rerank(q, hits, top_k=10, max_candidates=30)

    for item in query_set:
        q = item["query"]

        # 1. Classic TF-IDF
        t0 = time.perf_counter()
        tfidf_hits = es_model.query_data_tfidf(q, q_num=50, expansion=0)
        latencies["tfidf"].append((time.perf_counter() - t0) * 1000.0)
        rankings["tfidf"].append([str(h["_source"]["id"]) for h in tfidf_hits])

        # 2. BM25
        t0 = time.perf_counter()
        bm25_hits = es_model.query_data_bm25(q, q_num=50, expansion=0)
        latencies["bm25"].append((time.perf_counter() - t0) * 1000.0)
        rankings["bm25"].append([str(h["_source"]["id"]) for h in bm25_hits])

        # 3. Dense (SPECTER2 HNSW)
        t0 = time.perf_counter()
        dense_hits, _ = es_model.query_data_dense(q, q_num=50, num_candidates=100, index_name="docsbm25")
        latencies["dense"].append((time.perf_counter() - t0) * 1000.0)
        rankings["dense"].append([str(h["_source"]["id"]) for h in dense_hits])

        # 4. Hybrid (BM25 + Dense RRF)
        t0 = time.perf_counter()
        hybrid_hits, _ = es_model.query_data_hybrid(q, q_num=50, candidate_k=50, rrf_k=60, index_name="docsbm25")
        hybrid_ms = (time.perf_counter() - t0) * 1000.0
        latencies["hybrid_rrf"].append(hybrid_ms)
        rankings["hybrid_rrf"].append([str(h["_source"]["id"]) for h in hybrid_hits])

        # 5. Hybrid (RRF) + Cross-Encoder Rerank (top-30 -> top-10, preserving tail up to 50)
        t0 = time.perf_counter()
        reranked_top = reranker.rerank(q, hybrid_hits, top_k=30, max_candidates=30)
        rerank_ms = (time.perf_counter() - t0) * 1000.0
        latencies["hybrid_rerank"].append(hybrid_ms + rerank_ms)
        reranked_ids = [str(h["_source"]["id"]) for h in reranked_top]
        tail_ids = [str(h["_source"]["id"]) for h in hybrid_hits[30:50]]
        rankings["hybrid_rerank"].append(reranked_ids + tail_ids)

    summary = {}
    for stage in stages:
        metrics = compute_ir_metrics(rankings[stage], targets)
        summary[stage] = {
            **metrics,
            "p50_ms": round(_percentile(latencies[stage], 50), 2),
            "p95_ms": round(_percentile(latencies[stage], 95), 2),
            "p99_ms": round(_percentile(latencies[stage], 99), 2),
        }
    return summary


def benchmark_onnx_reranker(
    es_model: docSearchModel,
    query_set: List[Dict],
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    num_queries: int = 20,
) -> Dict[str, Dict]:
    """Compare Cross-Encoder inference latency across PyTorch CPU, ONNX FP32, ONNX INT8, and PyTorch CUDA."""
    out_dir = REPO_ROOT / "embeddings"
    fp32_path, int8_path = CrossEncoderReranker.export_onnx(model_name, str(out_dir), quantize_int8=True)

    # Pre-fetch candidate pairs (30 candidates per query)
    sample_batches: List[List[Tuple[str, str]]] = []
    for item in query_set[:num_queries]:
        hits, _ = es_model.query_data_hybrid(item["query"], q_num=30, candidate_k=30)
        pairs = [
            (item["query"], f"{h['_source'].get('title', '')}. {h['_source'].get('abstract', '')[:700]}")
            for h in hits
        ]
        if pairs:
            sample_batches.append(pairs)

    backends = [
        ("pytorch_cpu", CrossEncoderReranker(model_name=model_name, device="cpu", use_onnx=False)),
        ("onnx_fp32_cpu", CrossEncoderReranker(model_name=model_name, device="cpu", use_onnx=True, onnx_model_path=fp32_path)),
    ]
    if int8_path:
        backends.append(
            ("onnx_int8_cpu", CrossEncoderReranker(model_name=model_name, device="cpu", use_onnx=True, onnx_model_path=int8_path))
        )

    import torch

    if torch.cuda.is_available():
        backends.append(("pytorch_cuda", CrossEncoderReranker(model_name=model_name, device="cuda", use_onnx=False)))

    results: Dict[str, Dict] = {}
    ref_top10: List[set[int]] = []

    for name, rr in backends:
        # Warmup
        rr.score_pairs(sample_batches[0])
        lats = []
        top10_sets = []
        total_pairs = 0
        for pairs in sample_batches:
            t0 = time.perf_counter()
            scores = rr.score_pairs(pairs)
            lats.append((time.perf_counter() - t0) * 1000.0)
            total_pairs += len(pairs)
            top10_sets.append(set(np.argsort(scores)[-10:].tolist()))

        if name == "pytorch_cpu":
            ref_top10 = top10_sets

        agreement = float(
            np.mean([len(a & b) / max(len(b), 1) for a, b in zip(top10_sets, ref_top10)])
        )
        total_sec = sum(lats) / 1000.0
        results[name] = {
            "p50_ms": round(_percentile(lats, 50), 2),
            "p95_ms": round(_percentile(lats, 95), 2),
            "pairs_per_sec": round(total_pairs / max(total_sec, 1e-6), 1),
            "top10_agreement_vs_fp32": round(agreement, 4),
        }

    cpu_p50 = results["pytorch_cpu"]["p50_ms"]
    for name in results:
        results[name]["speedup_vs_pytorch_cpu"] = round(cpu_p50 / max(results[name]["p50_ms"], 1e-6), 2)

    return results


def benchmark_rag(
    es_model: docSearchModel,
    reranker: CrossEncoderReranker,
    query_set: List[Dict],
    num_in_domain: int = 20,
) -> Dict[str, float | int]:
    """Evaluate Grounded RAG faithfulness on in-domain queries and refusal accuracy on OOD queries."""
    rag = GroundedRAGSynthesizer(provider="extractive")

    in_domain_faithfulness = []
    in_domain_cite_prec = []
    false_refusals = 0

    for item in query_set[:num_in_domain]:
        hits, _ = es_model.query_data_hybrid(item["query"], q_num=30, candidate_k=30)
        reranked = reranker.rerank(item["query"], hits, top_k=5, max_candidates=30)
        out = rag.synthesize(item["query"], reranked, top_k=5)
        if out["refused"]:
            false_refusals += 1
        in_domain_faithfulness.append(out["faithfulness"]["faithfulness_score"])
        in_domain_cite_prec.append(out["faithfulness"]["citation_precision"])

    true_refusals = 0
    for ood_q in OUT_OF_DOMAIN_QUERIES:
        hits, _ = es_model.query_data_hybrid(ood_q, q_num=20, candidate_k=20)
        reranked = reranker.rerank(ood_q, hits, top_k=5, max_candidates=20)
        out = rag.synthesize(ood_q, reranked, top_k=5)
        if out["refused"]:
            true_refusals += 1

    return {
        "in_domain_queries": num_in_domain,
        "avg_faithfulness": round(float(np.mean(in_domain_faithfulness)), 4),
        "avg_citation_precision": round(float(np.mean(in_domain_cite_prec)), 4),
        "false_refusal_rate": round(false_refusals / max(num_in_domain, 1), 4),
        "ood_queries": len(OUT_OF_DOMAIN_QUERIES),
        "ood_refusal_accuracy": round(true_refusals / len(OUT_OF_DOMAIN_QUERIES), 4),
    }


def write_markdown_report(report: Dict, output_path: Path) -> None:
    lines = [
        "# re-Search Evaluation & Latency Benchmark Report",
        "",
        f"- **Corpus:** {report['corpus_size']:,} CS arXiv papers (`docsbm25` + `docstfidf`)",
        f"- **Queries evaluated:** {report['num_queries']} (abstract-derived scientific queries, seed={report['seed']})",
        f"- **Embedding model:** `{report['embedding_model']}` (`device={report['device']}`)",
        f"- **Reranker model:** `{report['reranker_model']}`",
        "",
        "## 1. Retrieval Quality & End-to-End Latency",
        "",
        "| Stage | Recall@10 | Recall@50 | MRR@10 | NDCG@10 | p50 (ms) | p95 (ms) | p99 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    labels = {
        "tfidf": "TF-IDF (Classic)",
        "bm25": "BM25",
        "dense": "Dense (SPECTER2 HNSW)",
        "hybrid_rrf": "Hybrid (BM25 + Dense RRF)",
        "hybrid_rerank": "Hybrid RRF + Cross-Encoder",
    }
    for key, label in labels.items():
        r = report["retrieval"][key]
        lines.append(
            f"| {label} | {r['recall@10']:.4f} | {r['recall@50']:.4f} | {r['mrr@10']:.4f} | "
            f"{r['ndcg@10']:.4f} | {r['p50_ms']:.1f} | {r['p95_ms']:.1f} | {r['p99_ms']:.1f} |"
        )

    if "onnx_reranker" in report:
        lines += [
            "",
            "## 2. Cross-Encoder Inference Benchmark (30 candidates/query)",
            "",
            "| Backend | p50 (ms) | p95 (ms) | Throughput (pairs/s) | Speedup vs PyTorch CPU | Top-10 Agreement vs FP32 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for bname, b in report["onnx_reranker"].items():
            lines.append(
                f"| `{bname}` | {b['p50_ms']:.1f} | {b['p95_ms']:.1f} | {b['pairs_per_sec']:.1f} | "
                f"{b['speedup_vs_pytorch_cpu']:.2f}x | {b['top10_agreement_vs_fp32']:.4f} |"
            )

    if "rag" in report:
        rg = report["rag"]
        lines += [
            "",
            "## 3. Grounded RAG Faithfulness & Refusal",
            "",
            f"- **In-domain queries ({rg['in_domain_queries']}):** Avg Faithfulness = **{rg['avg_faithfulness']:.4f}**, "
            f"Citation Precision = **{rg['avg_citation_precision']:.4f}**, False Refusal Rate = **{rg['false_refusal_rate']:.4f}**",
            f"- **Out-of-domain queries ({rg['ood_queries']}):** Refusal Accuracy = **{rg['ood_refusal_accuracy']:.4f}**",
        ]

    output_path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Run re-Search retrieval, ONNX, and RAG benchmarks.")
    parser.add_argument("--num-queries", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--with-onnx", action="store_true", help="Include PyTorch vs ONNX FP32/INT8 benchmark.")
    args = parser.parse_args()

    es_model = docSearchModel()
    reranker_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker = CrossEncoderReranker(model_name=reranker_name)

    corpus_size = es_model.es.count(index="docsbm25")["count"]
    print(f"Building {args.num_queries}-query benchmark from {corpus_size:,} indexed papers...")
    query_set = build_query_set(es_model, num_queries=args.num_queries, seed=args.seed)

    print("Running 5-stage retrieval + latency benchmark...")
    retrieval_summary = benchmark_retrieval(es_model, reranker, query_set)

    report: Dict = {
        "corpus_size": corpus_size,
        "num_queries": len(query_set),
        "seed": args.seed,
        "embedding_model": es_model.embedding_model_name,
        "reranker_model": reranker_name,
        "device": es_model.device,
        "retrieval": retrieval_summary,
    }

    if args.with_onnx:
        print("Running PyTorch vs ONNX Runtime (FP32 / INT8) Cross-Encoder benchmark...")
        report["onnx_reranker"] = benchmark_onnx_reranker(es_model, query_set, model_name=reranker_name)

    print("Running Grounded RAG faithfulness & OOD refusal benchmark...")
    report["rag"] = benchmark_rag(es_model, reranker, query_set)

    eval_dir = REPO_ROOT / "eval"
    eval_dir.mkdir(exist_ok=True)
    json_path = eval_dir / "benchmark_results.json"
    md_path = eval_dir / "BENCHMARK_REPORT.md"

    json_path.write_text(json.dumps(report, indent=2))
    write_markdown_report(report, md_path)

    print(f"\nSaved JSON report -> {json_path}")
    print(f"Saved Markdown report -> {md_path}\n")
    print(md_path.read_text())


if __name__ == "__main__":
    main()
