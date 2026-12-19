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
from search_engine.passage_extractor import chunk_sections, clean_pdf_text, parse_ar5iv_html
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

    def test_api_rag_missing_query_returns_400(self):
        resp = self.client.post("/api/rag/", data=json.dumps({"hits": []}), content_type="application/json")
        self.assertEqual(resp.status_code, 400)

    @patch("search_engine.views.get_search_service")
    def test_api_rag_returns_async_payload(self, mock_get_service):
        mock_service = MagicMock()
        mock_service.rag.synthesize.return_value = {
            "answer": "RAG combines retrieval with generation [1].",
            "refused": False,
            "provider": "gemini",
            "citations": [{"index": 1, "id": "2005.11401", "title": "RAG", "link": "http://arxiv.org/abs/2005.11401"}],
            "passages": [{"paper_index": 1, "paper_id": "2005.11401", "title": "RAG", "heading": "1 Intro", "source": "ar5iv", "passage_score": 6.2, "text": "RAG combines retrieval with generation.", "link": "http://arxiv.org/abs/2005.11401"}],
            "passage_extract_ms": 42.1,
            "faithfulness": {"faithfulness_score": 1.0, "citation_precision": 1.0, "sentence_grounded_ratio": 1.0, "valid_citations": 1},
            "context_overlap": 0.9,
        }
        mock_get_service.return_value = mock_service

        resp = self.client.post(
            "/api/rag/",
            data=json.dumps({"query": "what is RAG?", "hits": [{"_id": "1", "_source": {"id": "2005.11401"}}], "rerank": False}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.content)
        self.assertEqual(data["provider"], "gemini")
        self.assertIn("rag_ms", data)
        self.assertEqual(len(data["passages"]), 1)


class PassageExtractorTests(SimpleTestCase):
    def test_clean_pdf_text_preserves_numbers_and_strips_noise(self):
        raw = (
            "7\n0\n0\n2\nr\na\nM\n1\n3\n]\n"
            "1 Introduction\n"
            "We reduce SAT to 2-SAT with 94.2% accu-\nracy (cid:12) in O(n) time.\n"
            + ("More experimental details about 2-SAT polynomial reduction. " * 20)
            + "\nReferences\n[1] Some Old Paper 1999.\n"
        )
        cleaned = clean_pdf_text(raw)
        self.assertIn("2-SAT", cleaned)
        self.assertIn("94.2%", cleaned)
        self.assertIn("accuracy", cleaned)
        self.assertNotIn("(cid:12)", cleaned)
        self.assertNotIn("Some Old Paper 1999", cleaned)

    def test_parse_ar5iv_html_preserves_math_and_skips_bibliography(self):
        html = """
        <article class="ltx_document">
          <section class="ltx_section">
            <h2>1 Method</h2>
            <p>Our algorithm runs in <math alttext="O(n \\log n)">Onlogn</math> time with low memory overhead.</p>
          </section>
          <section class="ltx_section ltx_bibliography">
            <h2>References</h2>
            <p>Ref 1: Should be skipped completely from extracted passages.</p>
          </section>
        </article>
        """
        sections = parse_ar5iv_html(html)
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0]["heading"], "1 Method")
        self.assertIn(r"O(n \log n)", sections[0]["text"])

    def test_chunk_sections_sliding_window(self):
        long_text = " ".join(f"word{i}" for i in range(600))
        chunks = chunk_sections([{"heading": "3 Experiments", "text": long_text}], chunk_words=200, overlap_words=50)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0]["heading"], "3 Experiments")
        # Overlap check: word150..word199 should appear in both chunk 0 and chunk 1
        self.assertIn("word175", chunks[0]["text"])
        self.assertIn("word175", chunks[1]["text"])
