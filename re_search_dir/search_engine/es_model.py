
import os
from typing import List, Dict, Any
from elasticsearch import Elasticsearch
from dotenv import load_dotenv
import json
import logging

# Load environment variables
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MovieSearchModel:
    def __init__(self):
        es_url = "http://localhost:9200"
        if not es_url:
            raise ValueError("ELASTICSEARCH_URL environment variable not set")
        
        self.es = Elasticsearch(es_url)
        if not self.es.ping():
            raise ConnectionError("Cannot connect to Elasticsearch")
        logger.info("Connected to Elasticsearch successfully")

    def create_index(self, index_name: str, analysis_settings: Dict = None):
        """Create Elasticsearch index with custom settings"""
        default_settings = {
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "analysis": {
                    "analyzer": {
                        "custom_english_analyzer": {
                            "type": "custom",
                            "tokenizer": "standard",
                            "filter": [
                                "lowercase",
                                "english_stop",
                                "english_stemmer"
                            ]
                        }
                    },
                    "filter": {
                        "english_stop": {
                            "type": "stop",
                            "stopwords": "_english_"
                        },
                        "english_stemmer": {
                            "type": "stemmer",
                            "language": "english"
                        }
                    }
                }
            },
            "mappings": {
                "properties": {
                    "id": {"type": "text"},
                    "title": {"type": "text"},
                    "author": {"type": "text"},
                    "abstract": {"type": "text", "analyzer": "custom_english_analyzer"},
                    "body": {"type": "text", "analyzer": "custom_english_analyzer", "term_vector": "with_positions_offsets"},
                    "link":{"type":"text"}
                }
            }
        }
        
        if analysis_settings:
            default_settings["settings"]["analysis"].update(analysis_settings)

        if not self.es.indices.exists(index=index_name):
            self.es.indices.create(index=index_name, body=default_settings)
            logger.info(f"Created index: {index_name}")

    def index_movies(self, index_name: str, movies_data: List[Dict]):
        """Index movie documents into Elasticsearch"""
        for i, movie in enumerate(movies_data):
            self.es.index(
                index=index_name,
                id=i+1,
                body=movie
            )
        self.es.indices.refresh(index=index_name)
        logger.info(f"Indexed {len(movies_data)} movies into {index_name}")

    def query_data_bm25(self, q: str, q_num: int = 10) -> List[Dict]:
        """Query BM25 index"""
        return self._query_index('moviesbm25', q, q_num)

    def query_data_tfidf(self, q: str, q_num: int = 10) -> List[Dict]:
        """Query TF-IDF index"""
        return self._query_index('moviestfidf', q, q_num)

    def _query_index(self, index_name: str, query: str, size: int) -> List[Dict]:
        """Generic method to query any index"""
        search_body = {
            "query": {
                "bool": {
                    "should": [
                        {"match": {"title": {"boost": 4, "query": query}}},
                        {"match": {"body": {"boost": 2, "query": query,"analyzer": "custom_english_analyzer"}}}
                        # {"match": {"body": {"boost": 2, "query": query}}}
                    ]
                }
            },
            "highlight": {
                "fields": {
                    "body": {
                        "fragment_size": 200,
                        "number_of_fragments": 1,
                        "no_match_size": 200
                    }
                }
            }
        }
        
        try:
            response = self.es.search(index=index_name, body=search_body, size=size)
            return [(hit['_source'],hit) for hit in response['hits']['hits']]
        except Exception as e:
            logger.error(f"Error querying {index_name}: {e}")
            return []
