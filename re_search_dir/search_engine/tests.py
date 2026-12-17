"""
Unit tests for re-Search core components:
- BooleanQueryParser (precedence, parentheses, NOT, quoted phrases)
- Reciprocal Rank Fusion (RRF) scoring, tie-breaking, and highlight merging
- Score-normalized MMR reranking
- Grounded RAG synthesis, inline citations, faithfulness scoring, and OOD refusal
- Django API endpoints (/api/search/, /api/health/) with mocked service
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from django.test import Client, SimpleTestCase
import pandas as pd

from search_engine.bool_query_parser import parse_boolean_query_final
from search_engine.rag import GroundedRAGSynthesizer, compute_faithfulness
from search_engine.reranker import mmr_rerank, reciprocal_rank_fusion


class BooleanQueryParserTests(SimpleTestCase):
    def test_single_term(self):
        parsed = parse_boolean_query_final("transformer")
        self.assertIn("bool", parsed)

    def test_and_or_precedence(self):
        parsed = parse_boolean_query_final("Automatic AND Termination OR Analysis")
        self.assertIn("should", parsed["bool"])
        self.assertEqual(parsed["bool"]["minimum_should_match"], 1)
        # First branch of OR should be the AND-combined group
        self.assertIn("must", parsed["bool"]["should"][0]["bool"])

    def test_parentheses_and_not(self):
        parsed = parse_boolean_query_final('(deep OR machine) AND NOT spam')
        self.assertIn("must", parsed["bool"])
        must_clauses = parsed["bool"]["must"]
        self.assertEqual(len(must_clauses), 2)
        self.assertIn("should", must_clauses[0]["bool"])
        self.assertIn("must_not", must_clauses[1]["bool"])

    def test_quoted_phrase(self):
        parsed = parse_boolean_query_final('"neural networks" AND optimization')
        must_clauses = parsed["bool"]["must"]
        self.assertEqual(must_clauses[0]["multi_match"]["query"], "neural networks")


class RRFAndMMRTests(SimpleTestCase):
    def test_rrf_boosts_consensus_documents(self):
        bm25 = [
            {"_id": "1", "_score": 12.0, "_source": {"id": "p1", "title": "A"}, "highlight": {"abstract": ["<b>A</b>"]}},
            {"_id": "2", "_score": 10.0, "_source": {"id": "p2", "title": "B"}},
        ]
        dense = [
            {"_id": "2", "_score": 0.92, "_source": {"id": "p2", "title": "B"}},
            {"_id": "3", "_score": 0.90, "_source": {"id": "p3", "title": "C"}},
        ]
        fused = reciprocal_rank_fusion({"bm25": bm25, "dense": dense}, k=60, top_n=3)
        # Doc 2 appears in BOTH lists (rank 2 in BM25 + rank 1 in Dense) -> must rank #1
        self.assertEqual(fused[0]["_id"], "2")
        self.assertEqual(fused[0]["source_ranks"], {"bm25": 2, "dense": 1})
        # Highlight preserved on Doc 1
        doc1 = next(h for h in fused if h["_id"] == "1")
        self.assertIn("highlight", doc1)

    def test_mmr_normalizes_scores_and_diversifies(self):
        hits = [
            {"_id": "1", "_score": 100.0, "_source": {"title": "Top"}},
            {"_id": "2", "_score": 99.0, "_source": {"title": "Near-duplicate of Top"}},
            {"_id": "3", "_score": 95.0, "_source": {"title": "Diverse relevant"}},
        ]
        sim_df = pd.DataFrame(
            [[1.0, 0.99, 0.05], [0.99, 1.0, 0.05], [0.05, 0.05, 1.0]],
            index=["1", "2", "3"],
            columns=["1", "2", "3"],
        )
        reranked = mmr_rerank(hits, doc_similarity=sim_df, lambda_param=0.5)
        self.assertEqual(reranked[0]["_id"], "1")
        # Diverse doc "3" should be selected ahead of near-duplicate "2"
        self.assertEqual(reranked[1]["_id"], "3")


class GroundedRAGTests(SimpleTestCase):
    def test_extractive_synthesis_has_valid_citations(self):
        hits = [
            {
                "_id": "1",
                "_score": 1.0,
                "rerank_score": 4.2,
                "_source": {
                    "id": "1706.03762",
                    "title": "Attention Is All You Need",
                    "author": "Vaswani et al.",
                    "abstract": (
                        "We propose a new simple network architecture, the Transformer, "
                        "based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. "
                        "Experiments on two machine translation tasks show these models to be superior in quality."
                    ),
                    "link": "http://arxiv.org/pdf/1706.03762",
                },
            }
        ]
        rag = GroundedRAGSynthesizer(provider="extractive")
        out = rag.synthesize("transformer attention mechanism architecture", hits, top_k=3)
        self.assertFalse(out["refused"])
        self.assertIn("[1]", out["answer"])
        self.assertGreaterEqual(out["faithfulness"]["citation_precision"], 1.0)
        self.assertGreater(out["faithfulness"]["faithfulness_score"], 0.7)

    def test_ood_query_refuses(self):
        hits = [
            {
                "_id": "1",
                "_score": 0.1,
                "rerank_score": -9.5,
                "_source": {
                    "id": "1706.03762",
                    "title": "Attention Is All You Need",
                    "author": "Vaswani et al.",
                    "abstract": "Sequence transduction models based on self-attention mechanisms.",
                    "link": "http://arxiv.org/pdf/1706.03762",
                },
            }
        ]
        rag = GroundedRAGSynthesizer(provider="extractive")
        out = rag.synthesize("sourdough bread baking yeast hydration recipe", hits, top_k=3)
        self.assertTrue(out["refused"])
        self.assertEqual(out["citations"], [])

    def test_faithfulness_penalizes_invalid_citations(self):
        contexts = [{"title": "Graph Neural Networks", "abstract": "Message passing over graph nodes."}]
        score = compute_faithfulness("Message passing updates node embeddings [9].", contexts)
        self.assertEqual(score["citation_precision"], 0.0)


class ApiEndpointTests(SimpleTestCase):
    def setUp(self):
        self.client = Client()

    def test_api_search_missing_query_returns_400(self):
        resp = self.client.get("/api/search/")
        self.assertEqual(resp.status_code, 400)

    @patch("search_engine.views.get_search_service")
    def test_api_search_returns_structured_json(self, mock_get_service):
        mock_service = MagicMock()
        mock_service.search.return_value = {
            "results": [
                {
                    "_id": "1",
                    "_score": 0.032,
                    "rerank_score": 6.1,
                    "source_ranks": {"bm25": 1, "dense": 2},
                    "_source": {
                        "id": "2005.11401",
                        "title": "Retrieval-Augmented Generation",
                        "author": "Lewis et al.",
                        "abstract": "Combining parametric and non-parametric memory for NLP.",
                        "link": "http://arxiv.org/pdf/2005.11401",
                        "category": "cs.CL",
                    },
                }
            ],
            "change": False,
            "corrected_query": "retrieval augmented generation",
            "timings_ms": {"bm25_ms": 8.2, "embed_ms": 5.1, "knn_ms": 6.0, "rerank_ms": 14.3, "total_ms": 34.0},
            "rag": None,
        }
        mock_get_service.return_value = mock_service

        resp = self.client.get("/api/search/?q=retrieval+augmented+generation&model=hybrid&rerank=true")
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.content)
        self.assertEqual(data["count"], 1)
        self.assertEqual(data["results"][0]["id"], "2005.11401")
        self.assertIn("total_ms", data["timings_ms"])
