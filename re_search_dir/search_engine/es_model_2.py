
import os
from typing import List, Dict, Any
from elasticsearch import Elasticsearch
from dotenv import load_dotenv
import json
import logging
from bool_query_parser import parse_boolean_query_final

# Load environment variables
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class docSearchModel:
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
                                "kstem"
                            ]
                        },
                        "custom_author_analyzer": {
                            "type": "custom",
                            "tokenizer": "standard",
                            "filter": [
                                "lowercase"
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

    def index_docs(self, index_name: str, docs_data: List[Dict]):
        """Index doc documents into Elasticsearch"""
        for i, doc in enumerate(docs_data):
            self.es.index(
                index=index_name,
                id=i+1,
                body=doc
            )
        self.es.indices.refresh(index=index_name)
        logger.info(f"Indexed {len(docs_data)} docs into {index_name}")

    def query_data_bm25(self, q: str, q_num: int = 10) -> List[Dict]:
        """Query BM25 index"""
        return self._query_index('docsbm25', q, q_num)

    def query_data_tfidf(self, q: str, q_num: int = 10) -> List[Dict]:
        """Query TF-IDF index"""
        return self._query_index('docstfidf', q, q_num)
    
    def query_data_field_search(self, t: str, b: str, a: str,model_:str, q_num: int = 10) -> List[Dict]:
        if model_=='6':
            return self._query_index_field('docsbm25', t, b, a, q_num)
        else:
            return self._query_index_field('docstfidf', t, b, a, q_num)
        
    def query_data_bool(self, q: str, model:str, q_num: int = 10) -> List[Dict]:
        bool_query=parse_boolean_query_final(q)
        search_body = {
            "query": bool_query,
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
        if model=='6':
            try:
                response = self.es.search(index='docsbm25', body=search_body, size=q_num)
                return [hit for hit in response['hits']['hits']]
            except Exception as e:
                logger.error(f"Error in Boolean query: {e}")
                return []
        else:
            try:
                response = self.es.search(index='docstfidf', body=search_body, size=q_num)
                return [hit for hit in response['hits']['hits']]
            except Exception as e:
                logger.error(f"Error in Boolean query: {e}")
                return []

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
            print("RESPONSE:",response.keys())
            print("RHITS:",response['hits'].keys())
            return [hit for hit in response['hits']['hits']]
        except Exception as e:
            logger.error(f"Error querying {index_name}: {e}")
            return []
        
    def _query_index_field(self, index_name: str, title: str, body: str, author: str, size: int) -> List[Dict]:
        """Generic method to query any index"""
        title_w=0
        body_w=0
        author_w=0
        if title!="":
            title_w=100
        elif body!="":
            body_w=100
        elif author!="":
            author_w=100
        else:
            title_w=body_w=author_w=10


        search_body = {
            "query": {
                "bool": {
                    "should": [
                        {"match": {"title": {"boost": title_w, "query": title,"analyzer": "custom_author_analyzer"}}},
                        {"match": {"body": {"boost": body_w, "query": body,"analyzer": "custom_english_analyzer"}}},
                        {"match": {"author": {"boost": author_w, "query": author,"analyzer": "custom_author_analyzer"}}},
                        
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
            return [hit for hit in response['hits']['hits']]
        except Exception as e:
            logger.error(f"Error querying {index_name}: {e}")
            return []
        

    def more_like_this_query(self, index_name: str, doc_id: str, size: int = 5) -> list:
        """
        Retrieve documents similar to the document with `doc_id` using more_like_this query.
        
        :param es: Elasticsearch client instance.
        :param index_name: Index to search.
        :param doc_id: ID of the document to find similarity against.
        :param fields: List of fields to consider for similarity.
        :param size: Number of similar documents to return.
        :return: List of hits similar to the given document.
        """
        try:
            query_body = {
                "query": {
                    "more_like_this": {
                        "like": [
                            {
                                "_index": index_name,
                                "_id": doc_id
                            }
                        ],
                        "min_term_freq": 1,
                        "max_query_terms": 25
                    }
                }
            }
            response = self.es.search(index=index_name, body=query_body, size=size)
            return {x['_id']:x['_score'] for x in response['hits']['hits']}
        except Exception as e:
            print(f"Error running more_like_this query: {e}")
            return []

