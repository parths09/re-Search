"""
Elasticsearch search backend for re-Search.

Supports:
- Lexical retrieval: BM25 (`docsbm25`) and Classic TF-IDF (`docstfidf`)
- Dense vector retrieval: Elasticsearch 8.x HNSW kNN with `allenai/specter2_base`
- Hybrid retrieval: BM25 + Dense kNN combined via Reciprocal Rank Fusion (RRF)
- Field search, Boolean search, completion suggestions, spell-correction, and query expansion
"""

from __future__ import annotations

from functools import lru_cache
import logging
import os
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk
import nltk
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import torch
from tqdm import tqdm

from .bool_query_parser import parse_boolean_query_final
from .fast_query_expansion import FastQueryExpander
from .reranker import reciprocal_rank_fusion

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _ensure_nltk_resources() -> None:
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(name, quiet=True)
            except Exception as exc:
                logger.warning(f"Could not download NLTK resource '{name}': {exc}")


class docSearchModel:
    def __init__(
        self,
        es_url: Optional[str] = None,
        embedding_model_name: Optional[str] = None,
        load_embedding_model: bool = True,
    ):
        _ensure_nltk_resources()

        self.es_url = es_url or os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
        if not self.es_url:
            raise ValueError("ELASTICSEARCH_URL environment variable not set")

        self.es = Elasticsearch(self.es_url, request_timeout=30)
        self.max_docs = 2000
        if not self.es.ping():
            raise ConnectionError(f"Cannot connect to Elasticsearch at {self.es_url}")
        logger.info(f"Connected to Elasticsearch successfully ({self.es_url})")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Embedding device: {self.device}")
        if self.device == "cuda":
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

        self.embedding_model_name = embedding_model_name or os.getenv(
            "EMBEDDING_MODEL", "allenai/specter2_base"
        )
        self.embedding_model: Optional[SentenceTransformer] = None
        self.embedding_dim: int = 768
        self.query_expander: Optional[FastQueryExpander] = None

        if load_embedding_model:
            self.embedding_model = SentenceTransformer(self.embedding_model_name, device=self.device)
            self.embedding_dim = int(self.embedding_model.get_sentence_embedding_dimension() or 768)

            embeddings_dir = PROJECT_ROOT / "embeddings"
            try:
                self.query_expander = FastQueryExpander(
                    embedding_model=self.embedding_model,
                    cache_dir=str(embeddings_dir),
                    cache_prefix="arxiv",
                )
                logger.info("Fast query expansion enabled")
            except Exception as e:
                logger.warning(f"Could not load precomputed term embeddings ({e}); fallback enabled")
                self.query_expander = None

        self._encode_cached = lru_cache(maxsize=512)(self._encode_uncached)

        logging.getLogger("elastic_transport").setLevel(logging.WARNING)
        logging.getLogger("elasticsearch").setLevel(logging.WARNING)

    def _encode_uncached(self, text: str) -> Tuple[float, ...]:
        if self.embedding_model is None:
            raise RuntimeError("Embedding model is not loaded")
        vec = self.embedding_model.encode(
            text,
            convert_to_tensor=False,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return tuple(float(x) for x in np.asarray(vec, dtype=np.float32))

    def encode_query(self, query: str) -> List[float]:
        """Encode and L2-normalize a query string with LRU caching."""
        return list(self._encode_cached(query.strip()))

    def create_index(
        self,
        index_name: str,
        analysis_settings: Optional[Dict] = None,
        similarity_type: Optional[str] = None,
        include_vectors: bool = True,
        embedding_dim: Optional[int] = None,
    ):
        """
        Create an Elasticsearch index with custom analyzers, optional classic TF-IDF
        similarity, and optional HNSW dense_vector field for hybrid search.
        """
        if similarity_type is None:
            similarity_type = "classic" if "tfidf" in index_name.lower() else "BM25"

        dims = embedding_dim or self.embedding_dim

        text_field_extra: Dict = {}
        similarity_settings: Dict = {}
        if similarity_type == "classic":
            similarity_settings = {
                "similarity": {
                    "tfidf_classic": {
                        "type": "scripted",
                        "script": {
                            "source": (
                                "double tf = Math.sqrt(doc.freq); "
                                "double idf = Math.log((field.docCount + 1.0) / (term.docFreq + 1.0)) + 1.0; "
                                "double norm = 1.0 / Math.sqrt(doc.length); "
                                "return query.boost * tf * idf * norm;"
                            )
                        },
                    }
                }
            }
            text_field_extra = {"similarity": "tfidf_classic"}

        properties: Dict = {
            "id": {"type": "keyword"},
            "title": {"type": "text", **text_field_extra},
            "title_suggest": {"type": "completion"},
            "author": {"type": "text", "analyzer": "custom_author_analyzer"},
            "abstract": {
                "type": "text",
                "analyzer": "custom_english_analyzer",
                "term_vector": "with_positions_offsets",
                **text_field_extra,
            },
            "abstract_suggest": {"type": "completion"},
            "body": {
                "type": "text",
                "analyzer": "custom_english_analyzer",
                "term_vector": "with_positions_offsets",
                **text_field_extra,
            },
            "auto_corrections": {
                "type": "text",
                "fields": {"trigram": {"type": "text", "analyzer": "trigram_analyzer"}},
            },
            "link": {"type": "keyword"},
            "category": {"type": "keyword"},
        }

        if include_vectors:
            properties["embedding"] = {
                "type": "dense_vector",
                "dims": dims,
                "index": True,
                "similarity": "cosine",
                "index_options": {
                    "type": "hnsw",
                    "m": 16,
                    "ef_construction": 100,
                },
            }

        default_settings: Dict = {
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "index": {
                    "max_result_window": 10000,
                },
                **similarity_settings,
                "analysis": {
                    "analyzer": {
                        "custom_english_analyzer": {
                            "type": "custom",
                            "tokenizer": "standard",
                            "filter": ["lowercase", "english_stop", "english_stemmer"],
                        },
                        "custom_author_analyzer": {
                            "type": "custom",
                            "tokenizer": "standard",
                            "filter": ["lowercase"],
                        },
                        "trigram_analyzer": {
                            "type": "custom",
                            "tokenizer": "standard",
                            "filter": ["lowercase", "shingle_filter"],
                        },
                    },
                    "filter": {
                        "english_stop": {"type": "stop", "stopwords": "_english_"},
                        "english_stemmer": {"type": "stemmer", "language": "english"},
                        "shingle_filter": {
                            "type": "shingle",
                            "min_shingle_size": 3,
                            "max_shingle_size": 3,
                        },
                    },
                },
            },
            "mappings": {"properties": properties},
        }

        if analysis_settings:
            default_settings["settings"]["analysis"].update(analysis_settings)

        if not self.es.indices.exists(index=index_name):
            self.es.indices.create(index=index_name, body=default_settings)
            logger.info(
                f"Created index '{index_name}' (similarity={similarity_type}, vectors={include_vectors})"
            )

    def index_docs_bulk(
        self,
        index_name: str,
        docs_data: List[Dict],
        embeddings: Optional[np.ndarray] = None,
        chunk_size: int = 200,
    ) -> Tuple[int, int]:
        """Bulk-index documents (and optional dense vectors) into Elasticsearch."""

        def _actions():
            for i, doc in enumerate(docs_data):
                source = dict(doc)
                source["title_suggest"] = (doc.get("title") or "")[:200]
                source["abstract_suggest"] = (doc.get("abstract") or "")[:200]
                source["auto_corrections"] = (
                    f"{doc.get('title', '')} {doc.get('author', '')} {doc.get('abstract', '')}"
                ).strip()
                if embeddings is not None and i < len(embeddings):
                    source["embedding"] = embeddings[i].astype(np.float32).tolist()

                yield {
                    "_index": index_name,
                    "_id": str(i + 1),
                    "_source": source,
                }

        success, errors = bulk(
            self.es,
            tqdm(_actions(), total=len(docs_data), desc=f"Bulk indexing {index_name}", unit="doc"),
            chunk_size=chunk_size,
            request_timeout=120,
            raise_on_error=False,
        )
        self.es.indices.refresh(index=index_name)
        err_count = len(errors) if isinstance(errors, list) else int(errors)
        logger.info(f"Indexed {success} docs into '{index_name}' ({err_count} errors)")
        return int(success), err_count

    def index_docs(self, index_name: str, docs_data: List[Dict]):
        """Backward-compatible wrapper around fast bulk indexing."""
        return self.index_docs_bulk(index_name, docs_data)

    def suggest_correction(self, query: str, index_name: str) -> str:
        """Return suggested spell/phrase correction for query (or original query on failure)."""
        if not query or not query.strip():
            return query

        suggested_body = {
            "suggest": {
                "text": query,
                "term_suggestion": {
                    "term": {
                        "field": "auto_corrections",
                        "suggest_mode": "missing",
                        "max_edits": 2,
                        "prefix_length": 1,
                        "min_word_length": 4,
                        "min_doc_freq": 1,
                        "size": 1,
                    }
                },
                "phrase_suggestion": {
                    "phrase": {
                        "field": "auto_corrections.trigram",
                        "size": 1,
                        "gram_size": 3,
                        "confidence": 0.5,
                        "max_errors": 4.0,
                        "direct_generator": [
                            {
                                "field": "title",
                                "suggest_mode": "always",
                                "min_word_length": 3,
                                "min_doc_freq": 1,
                                "max_term_freq": 10,
                            }
                        ],
                        "collate": {
                            "query": {"source": {"match": {"body": "{{suggestion}}"}}},
                            "prune": True,
                        },
                    }
                },
            }
        }
        try:
            response = self.es.search(index=index_name, body=suggested_body, size=0)
            phrase_suggestions = response["suggest"]["phrase_suggestion"][0]["options"]
            if phrase_suggestions and phrase_suggestions[0]["score"] > 0.01:
                return phrase_suggestions[0]["text"]

            term_suggestions = response["suggest"]["term_suggestion"]
            corrected_terms = [
                term["options"][0]["text"] if term["options"] else term["text"]
                for term in term_suggestions
            ]
            return " ".join(corrected_terms)
        except Exception as e:
            logger.error(f"Error in suggest_correction: {e}")
            return query

    @staticmethod
    def _highlight_spec() -> Dict:
        return {
            "require_field_match": False,
            "fields": {
                "body": {
                    "fragment_size": 500,
                    "number_of_fragments": 1,
                    "no_match_size": 500,
                    "pre_tags": ["<b>"],
                    "post_tags": ["</b>"],
                },
                "abstract": {
                    "fragment_size": 500,
                    "number_of_fragments": 1,
                    "no_match_size": 500,
                    "pre_tags": ["<b>"],
                    "post_tags": ["</b>"],
                },
            },
        }

    def query_data_bm25(self, q: str, q_num: int = 10, expansion: int = 0) -> List[Dict]:
        """Query BM25 index."""
        results: List[Dict] = []
        if expansion == 0:
            results = self._query_index("docsbm25", q, q_num)
        elif expansion == 1:
            expanded_query = self.query_expansion_synonyms(q, k=3)
            results = self._query_index("docsbm25", q, q_num, expanded_query=expanded_query)
            return results

        if expansion == 2 or not results:
            expanded_query = self.query_expansion_embedding(q, k=5, index_name="docsbm25")
            results = self._query_index("docsbm25", q, q_num, expanded_query=expanded_query)
        return results

    def query_data_tfidf(self, q: str, q_num: int = 10, expansion: int = 0) -> List[Dict]:
        """Query Classic TF-IDF index."""
        results: List[Dict] = []
        if expansion == 0:
            results = self._query_index("docstfidf", q, q_num)
        elif expansion == 1:
            expanded_query = self.query_expansion_synonyms(q, k=3)
            results = self._query_index("docstfidf", q, q_num, expanded_query=expanded_query)
            return results

        if expansion == 2 or not results:
            expanded_query = self.query_expansion_embedding(q, k=5, index_name="docstfidf")
            results = self._query_index("docstfidf", q, q_num, expanded_query=expanded_query)
        return results

    def query_data_dense(
        self,
        q: str,
        q_num: int = 10,
        num_candidates: int = 100,
        index_name: str = "docsbm25",
    ) -> Tuple[List[Dict], Dict[str, float]]:
        """Dense vector retrieval using Elasticsearch HNSW kNN over SPECTER2 embeddings."""
        t0 = time.perf_counter()
        query_vec = self.encode_query(q)
        embed_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        knn_body = {
            "knn": {
                "field": "embedding",
                "query_vector": query_vec,
                "k": q_num,
                "num_candidates": max(num_candidates, q_num * 2),
            },
            "_source": {"excludes": ["embedding", "body"]},
            "size": q_num,
        }
        try:
            response = self.es.search(index=index_name, body=knn_body)
            hits = list(response["hits"]["hits"])
        except Exception as e:
            logger.error(f"Error in dense kNN query on '{index_name}': {e}")
            hits = []
        knn_ms = (time.perf_counter() - t1) * 1000.0

        return hits, {"embed_ms": round(embed_ms, 2), "knn_ms": round(knn_ms, 2)}

    def query_data_hybrid(
        self,
        q: str,
        q_num: int = 10,
        candidate_k: int = 50,
        rrf_k: int = 60,
        expansion: int = 0,
        index_name: str = "docsbm25",
    ) -> Tuple[List[Dict], Dict[str, float]]:
        """
        Hybrid retrieval combining BM25 lexical search and Dense kNN search via
        Reciprocal Rank Fusion (RRF).
        """
        fetch_k = max(candidate_k, q_num)

        t_bm25 = time.perf_counter()
        bm25_hits = self.query_data_bm25(q, q_num=fetch_k, expansion=expansion)
        bm25_ms = (time.perf_counter() - t_bm25) * 1000.0

        dense_hits, dense_timings = self.query_data_dense(
            q,
            q_num=fetch_k,
            num_candidates=max(100, fetch_k * 2),
            index_name=index_name,
        )

        t_rrf = time.perf_counter()
        fused = reciprocal_rank_fusion(
            {"bm25": bm25_hits, "dense": dense_hits},
            k=rrf_k,
            top_n=q_num,
        )
        rrf_ms = (time.perf_counter() - t_rrf) * 1000.0

        timings = {
            "bm25_ms": round(bm25_ms, 2),
            "embed_ms": dense_timings["embed_ms"],
            "knn_ms": dense_timings["knn_ms"],
            "rrf_ms": round(rrf_ms, 2),
        }
        return fused, timings

    def query_data_field_search(
        self, t: str, b: str, a: str, model_: str, q_num: int = 10, expansion: int = 0
    ) -> List[Dict]:
        if model_.upper() in ("BM25", "HYBRID", "DENSE"):
            return self._query_index_field("docsbm25", t, b, a, q_num, expansion)
        return self._query_index_field("docstfidf", t, b, a, q_num, expansion)

    def query_data_bool(self, q: str, model: str, q_num: int = 10) -> List[Dict]:
        bool_query = parse_boolean_query_final(q)
        search_body = {
            "query": bool_query,
            "_source": {"excludes": ["embedding", "body"]},
            "highlight": self._highlight_spec(),
        }
        target_index = "docsbm25" if model.upper() in ("BM25", "HYBRID", "DENSE") else "docstfidf"
        try:
            response = self.es.search(index=target_index, body=search_body, size=q_num)
            return list(response["hits"]["hits"])
        except Exception as e:
            logger.error(f"Error in Boolean query: {e}")
            return []

    def _query_index(
        self, index_name: str, query: str, size: int, expanded_query: str = ""
    ) -> List[Dict]:
        should_clauses = [
            {"match": {"title": {"boost": 4, "query": query}}},
            {"match": {"abstract": {"boost": 2.5, "query": query, "analyzer": "custom_english_analyzer"}}},
            {"match": {"body": {"boost": 2, "query": query, "analyzer": "custom_english_analyzer"}}},
        ]
        if expanded_query:
            should_clauses.append(
                {
                    "match": {
                        "body": {
                            "boost": 1.75,
                            "query": expanded_query,
                            "analyzer": "custom_english_analyzer",
                        }
                    }
                }
            )

        search_body = {
            "query": {"bool": {"should": should_clauses}},
            "_source": {"excludes": ["embedding", "body"]},
            "highlight": self._highlight_spec(),
        }
        try:
            response = self.es.search(index=index_name, body=search_body, size=size)
            return list(response["hits"]["hits"])
        except Exception as e:
            logger.error(f"Error querying {index_name}: {e}")
            return []

    def _query_index_field(
        self, index_name: str, title: str, body: str, author: str, size: int, expansion: int = 0
    ) -> List[Dict]:
        should_clauses = []
        if title:
            should_clauses.append(
                {"match": {"title": {"boost": 100, "query": title, "analyzer": "custom_author_analyzer"}}}
            )
        if body:
            should_clauses.append(
                {"match": {"body": {"boost": 100, "query": body, "analyzer": "custom_english_analyzer"}}}
            )
            expanded_body = ""
            if expansion == 1:
                expanded_body = self.query_expansion_synonyms(query=body, k=3)
            elif expansion == 2:
                expanded_body = self.query_expansion_embedding(query=body, k=5, index_name=index_name)
            if expanded_body:
                should_clauses.append(
                    {
                        "match": {
                            "body": {
                                "boost": 50,
                                "query": expanded_body,
                                "analyzer": "custom_english_analyzer",
                            }
                        }
                    }
                )
        if author:
            should_clauses.append(
                {"match": {"author": {"boost": 100, "query": author, "analyzer": "custom_author_analyzer"}}}
            )

        if not should_clauses:
            return []

        search_body = {
            "query": {"bool": {"should": should_clauses}},
            "_source": {"excludes": ["embedding", "body"]},
            "highlight": self._highlight_spec(),
        }
        try:
            response = self.es.search(index=index_name, body=search_body, size=size)
            return list(response["hits"]["hits"])
        except Exception as e:
            logger.error(f"Error querying {index_name}: {e}")
            return []

    def query_expansion_synonyms(self, query: str, k: int = 3) -> str:
        tokens = query.lower().split()
        synonyms = set()
        for token in tokens:
            synsets = nltk.corpus.wordnet.synsets(token)
            for syn in synsets:
                for lemma in syn.lemmas()[:2]:
                    word = lemma.name().replace("_", " ")
                    if word != token and word not in synonyms:
                        synonyms.add(word)
        expanded_terms = list(synonyms)[:k]
        if expanded_terms:
            return query + " " + " ".join(expanded_terms)
        return query

    def query_expansion_embedding(self, query: str, index_name: str, k: int = 3) -> str:
        """Expand query using precomputed term embeddings (fast) or document-based fallback."""
        if self.query_expander is not None:
            try:
                return self.query_expander.expand_query_fast(
                    query=query,
                    k=k,
                    similarity_threshold=0.75,
                )
            except Exception as e:
                logger.warning(f"Fast expansion failed: {e}, falling back to document-based expansion")

        return self.fallback_query_expansion_embedding(query, index_name, k)

    def fallback_query_expansion_embedding(self, query: str, index_name: str, k: int = 3) -> str:
        if self.embedding_model is None:
            return query

        initial_search = {
            "query": {
                "bool": {
                    "should": [
                        {"match": {"title": {"boost": 4, "query": query}}},
                        {"match": {"abstract": {"boost": 3, "query": query}}},
                    ]
                }
            },
            "_source": ["title", "abstract"],
            "size": 100,
        }
        try:
            response = self.es.search(index=index_name, body=initial_search)
            docs = response["hits"]["hits"]
            if not docs:
                return query
        except Exception as e:
            logger.error(f"Error in fallback expansion search: {e}")
            return query

        candidates = self._extract_terms(docs)
        if not candidates:
            return query

        ranked = self._rank_terms_by_embedding(query, candidates, k=k)
        if not ranked:
            return query
        return query + " " + " ".join(ranked)

    def _extract_terms(self, docs: List[Dict]) -> List[str]:
        candidates = []
        stop_words = set(nltk.corpus.stopwords.words("english"))
        for doc in docs[:100]:
            title = doc["_source"].get("title", "")
            abstract = doc["_source"].get("abstract", "")
            text = f"{title} {abstract}".strip()
            if not text:
                continue
            tokens = nltk.word_tokenize(text.lower())
            filtered = [t for t in tokens if t.isalnum() and t not in stop_words and len(t) > 3]
            if len(filtered) < 3:
                continue
            pos_tags = nltk.pos_tag(filtered)
            for word, pos in pos_tags:
                if pos.startswith("NN") and len(word) > 5:
                    candidates.append(word)
        return candidates

    def _rank_terms_by_embedding(self, query: str, candidate_terms: List[str], k: int = 5) -> List[str]:
        if not candidate_terms or self.embedding_model is None:
            return []

        query_tokens = set(query.lower().split())
        candidates = []
        seen_normalized = set()
        for term in candidate_terms:
            term_tokens = set(term.lower().split())
            if query_tokens & term_tokens:
                continue
            normalized = " ".join(t.rstrip("s") for t in term_tokens)
            if normalized in seen_normalized:
                continue
            candidates.append(term)
            seen_normalized.add(normalized)

        if not candidates:
            return []

        query_embedding = self.embedding_model.encode(query, convert_to_tensor=False)
        candidate_embeddings = self.embedding_model.encode(candidates, convert_to_tensor=False)
        similarities = cosine_similarity(query_embedding.reshape(1, -1), candidate_embeddings)[0]
        term_scores = sorted(zip(candidates, similarities), key=lambda x: x[1], reverse=True)
        return [term for term, score in term_scores[: k * 2] if score > 0.65][:k]

    def suggest_queries(self, incomplete_query: str, n: int = 5) -> list:
        """Return up to n autocomplete suggestions via Elasticsearch Completion Suggester."""
        if not incomplete_query or not incomplete_query.strip():
            return []

        suggestions = set()
        for field_name, suggest_key in [("title_suggest", "title-suggest"), ("abstract_suggest", "abstract-suggest")]:
            if len(suggestions) >= n:
                break
            suggest_body = {
                "suggest": {
                    suggest_key: {
                        "prefix": incomplete_query,
                        "completion": {
                            "field": field_name,
                            "fuzzy": {"fuzziness": "auto"},
                            "size": n - len(suggestions),
                        },
                    }
                }
            }
            for idx in ("docsbm25", "docstfidf"):
                if not self.es.indices.exists(index=idx):
                    continue
                try:
                    response = self.es.search(index=idx, body=suggest_body, size=0)
                    options = response["suggest"][suggest_key][0].get("options", [])
                    for opt in options:
                        suggestions.add(opt["text"])
                except Exception as e:
                    logger.debug(f"Completion suggest error on {idx}.{field_name}: {e}")
                if len(suggestions) >= n:
                    break

        return list(suggestions)[:n]

    def more_like_this_query(self, index_name: str, doc_id: str, size: int = 5) -> Dict[str, float]:
        query = {
            "query": {
                "more_like_this": {
                    "fields": ["title", "abstract", "body"],
                    "like": [{"_index": index_name, "_id": doc_id}],
                    "min_term_freq": 1,
                    "max_query_terms": 12,
                }
            }
        }
        try:
            response = self.es.search(index=index_name, body=query, size=size)
            return {hit["_id"]: hit["_score"] for hit in response["hits"]["hits"]}
        except Exception as e:
            logger.error(f"Error in more_like_this_query: {e}")
            return {}
