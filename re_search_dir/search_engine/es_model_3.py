
from typing import List, Dict
from elasticsearch import Elasticsearch
from dotenv import load_dotenv
import logging
from tqdm import tqdm

from bool_query_parser import parse_boolean_query_final

from sentence_transformers import SentenceTransformer
import torch
from sklearn.metrics.pairwise import cosine_similarity

import nltk
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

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
        self.max_docs = 2000
        if not self.es.ping():
            raise ConnectionError("Cannot connect to Elasticsearch")
        logger.info("Connected to Elasticsearch successfully")

        # Load embedding model
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")
        if self.device == 'cuda':
            print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        # self.device ='cpu'  # Force CPU usage
        
        self.embedding_model = SentenceTransformer('allenai/specter2_base', device=self.device)
        logging.getLogger('elastic_transport').setLevel(logging.WARNING)
        logging.getLogger('elasticsearch').setLevel(logging.WARNING)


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
        length = len(docs_data)
        for i, doc in enumerate(tqdm(docs_data, desc="Indexing", unit="doc")):
            self.es.index(
                index=index_name,
                id=i+1,
                body=doc

            )
        self.es.indices.refresh(index=index_name)
        logger.info(f"Indexed {len(docs_data)} docs into {index_name}")

    def query_data_bm25(self, q: str, q_num: int = 10,expansion: int = 0) -> List[Dict]:
        
        """Query BM25 index"""
        results=[]
        if expansion==0:
            results = self._query_index('docsbm25', q, q_num)

        if expansion==1: #Only synonyms
                print("Expanding query...",end='\r')
                expanded_query = self.query_expansion_synonyms(q, k=3)
                print("Expanded query:", expanded_query)
                results = self._query_index('docsbm25', expanded_query, q_num)
                return results

        if expansion==2 or not results:# embedding or no results(fallback)
             print("Expanding query...",end='\r')
             expanded_query = self.query_expansion_embedding(q, k=5,index_name='docsbm25')
             print("Expanded query:", expanded_query)
             results = self._query_index('docsbm25', expanded_query, q_num)
        return results

    def query_data_tfidf(self, q: str, q_num: int = 10,expansion: int = 0 ) -> List[Dict]:
        """Query TF-IDF index"""
        results=[]
        if expansion==0:
            results = self._query_index('docstfidf', q, q_num)
        if expansion==1: #Only synonyms
                print("Expanding query...",end='\r')
                expanded_query = self.query_expansion_synonyms(q, k=3)
                print("Expanded query:", expanded_query)
                results = self._query_index('docstfidf', expanded_query, q_num)
                return results
        if expansion==2 or not results:# embedding or no results(fallback)
             print("Expanding query...",end='\r')
             expanded_query = self.query_expansion_embedding(q, k=5,index_name='docstfidf')
             print("Expanded query:", expanded_query)
             results = self._query_index('docstfidf', expanded_query, q_num)
        return results

    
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
            return [hit for hit in response['hits']['hits']]
        except Exception as e:
            logger.error(f"Error querying {index_name}: {e}")
            return []
        
    def _query_index_bool(self, index_name: str, query: str, size: int) -> List[Dict]:
        """Generic method to query any index"""
        search_body = {
            "query": {
                "bool": {
                    "should": [
                        {"match": {"title": {"boost": 4, "query": query}}},
                        {"match": {"body": {"boost": 2, "query": query,"analyzer": "custom_english_analyzer"}}}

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
        

    def query_expansion_synonyms(self, query: str,k: int = 3) -> str:
        tokens = query.lower().split()
        synonyms = set()
        for token in tokens:
            synsets = nltk.corpus.wordnet.synsets(token)
            for syn in synsets:
                for lemma in syn.lemmas()[:2]:
                    word = lemma.name().replace('_', ' ')
                    if word != token and word not in synonyms:
                        synonyms.add(word)
        expanded_terms = list(synonyms)[:k]
        if expanded_terms:
            expanded_query = query + " " + " ".join(expanded_terms)
            print(f"Expansion terms added: {expanded_terms}")
            return expanded_query
        return query

    #query expansion using embeddings - to be implemented

    def query_expansion_embedding(self, query: str, index_name: str, k: int = 3) -> str:
        """Expand query using document-based term extraction"""
        logger.info(f"Expanding query: '{query}'")
        
        # Try initial search
        initial_search = {
            "query": {
                "bool": {
                    "should": [
                        {"match": {"title": {"boost": 4, "query": query}}},
                        {"match": {"abstract": {"boost": 3, "query": query}}},
                        {"match": {"body": {"boost": 1, "query": query, "analyzer": "custom_english_analyzer"}}}
                    ]
                }
            },
            "size": (self.max_docs/2 if self.max_docs < 2000 else 5000)
        }
        
        try:
            response = self.es.search(index=index_name, body=initial_search)
            docs = response['hits']['hits']
            
            # Fallback: if no results, try individual query tokens
            if not docs:
                logger.warning("No initial results, trying fallback with individual terms")
                query_tokens = query.split()
                
                fallback_search = {
                    "query": {
                        "bool": {
                            "should": [
                                {"match": {"title": {"query": token, "boost": 2}}} 
                                for token in query_tokens
                            ] + [
                                {"match": {"abstract": token}} 
                                for token in query_tokens
                            ],
                            "minimum_should_match": 1
                        }
                    },
                    "size": (self.max_docs/2 if self.max_docs < 2000 else 5000)
                }
                
                response = self.es.search(index=index_name, body=fallback_search)
                docs = response['hits']['hits']
            
            if not docs:
                logger.warning("Still no documents found for expansion")
                return query
            
            
        except Exception as e:
            logger.error(f"Error in expansion search: {e}")
            return query
        
        # Extract candidate terms
        expansion_candidates = self._extract_terms(docs)
        
        if not expansion_candidates:
            logger.warning("No expansion candidates extracted")
            return query
        
        # Rank by semantic similarity
        ranked = self._rank_terms_by_embedding(query, expansion_candidates, k=k)
        
        if not ranked:
            logger.info("No valid expansion terms found")
            return query
        
        # Build expanded query
        print(f"Expansion terms added: {ranked}")
        expanded_query = query + " " + " ".join(ranked)
        
        return expanded_query
    
    def _extract_terms(self, docs: List[Dict]) -> List[str]:
        """Fast extraction using POS, then embedding ranking handles quality"""
        candidates = []
        
        for doc in docs[:1000]:
            title = doc['_source'].get('title', '')
            abstract = doc['_source'].get('abstract', '')
            text = f"{title} {abstract}"
            
            if not text.strip():
                continue
            
            tokens = nltk.word_tokenize(text.lower())
            stop_words = set(nltk.corpus.stopwords.words('english'))
            filtered = [t for t in tokens if t.isalnum() and t not in stop_words and len(t) > 3]
            
            if len(filtered) < 3:
                continue
            
            pos_tags = nltk.pos_tag(filtered)
            
            # Extract bigrams
            # for i in range(len(pos_tags) - 1):
            #     word1, pos1 = pos_tags[i]
            #     word2, pos2 = pos_tags[i + 1]
                
            #     if ((pos1.startswith(('JJ', 'NN')) and pos2.startswith('NN'))):
            #         candidates.append(f"{word1} {word2}")
            
            # Add longer nouns
            for word, pos in pos_tags:
                if pos.startswith('NN') and len(word) > 5:
                    candidates.append(word)
        
        return candidates
    def _rank_terms_by_embedding(self, query: str, candidate_terms: List[str], k: int = 5) -> List[str]:
        """Filter and rank candidate terms by similarity to query"""
        
        if not candidate_terms:
            return []
        
        # Filter overlapping terms and deduplicate
        query_lower = query.lower()
        query_tokens = set(query_lower.split())
        
        candidates = []
        seen_normalized = set()
        
        for term in candidate_terms:  # Already unique from Counter
            term_lower = term.lower()
            term_tokens = set(term_lower.split())
            
            # Skip if overlaps with query
            if query_tokens & term_tokens:
                continue
            
            # Deduplicate (handle plurals)
            normalized = ' '.join([t.rstrip('s') for t in term_tokens])
            
            if normalized in seen_normalized:
                continue
            
            candidates.append(term)
            seen_normalized.add(normalized)
        
        if not candidates:
            logger.warning("No valid candidates after filtering")
            return []
        
        # Encode and rank by similarity
        query_embedding = self.embedding_model.encode(query, convert_to_tensor=False)
        candidate_embeddings = self.embedding_model.encode(candidates, convert_to_tensor=False)  # ✅ Use 'candidates'!

        similarities = cosine_similarity(query_embedding.reshape(1, -1), candidate_embeddings)[0]

        # Sort by similarity
        term_scores = list(zip(candidates, similarities))
        term_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Get top-k with similarity threshold
        top_terms = [term for term, score in term_scores[:k * 2]if score > 0.65 ][:k]
        
        
        return top_terms
    
    # def suggest_queries(self, incomplete_query: str, n: int = 5) -> list:
    #     """
    #     Returns up to n suggested query completions based on the incomplete input.
    #     Uses Elasticsearch's completion suggester on title and/or body fields.
    #     """
    #     suggest_body = {
    #         "suggest": {
    #             "text": incomplete_query,
    #             "simple_phrase": {
    #                 "phrase": {
    #                     "field": "body",
    #                     "size": n,
    #                     "gram_size": 2,
    #                     "direct_generator": [{
    #                         "field": "body",
    #                         "suggest_mode": "popular"
    #                     }],
    #                     "highlight": {
    #                         "pre_tag": "<em>",
    #                         "post_tag": "</em>"
    #                     }
    #                 }
    #             }
    #         }
    #     }
        
    #     suggestions = set()
    #     try:
    #         # Try suggestions from both BM25 and TFIDF indices, combine results for more robustness
    #         for idx in ["docsbm25", "docstfidf"]:
    #             if self.es.indices.exists(index=idx):
    #                 resp = self.es.search(index=idx, body=suggest_body)
    #                 # Each suggestion is in resp['suggest']['simple_phrase'][0]['options']
    #                 options = resp['suggest']['simple_phrase'][0].get("options", [])
    #                 for opt in options:
    #                     suggestions.add(opt['text'])
    #     except Exception as e:
    #         logger.error(f"Suggestion error: {e}")
    #         print(f"Suggestion error: {e}")
    #         return []

    #     # Also add basic prefix-matching titles as fallback
    #     if len(suggestions) < n:
    #         query = {
    #             "query": {
    #                 "prefix": {
    #                     "title": incomplete_query.lower()
    #                 }
    #             },
    #             "_source": ["title"],
    #             "size": n-len(suggestions)
    #         }
    #         for idx in ["docsbm25", "docstfidf"]:
    #             if self.es.indices.exists(index=idx):
    #                 try:
    #                     resp = self.es.search(index=idx, body=query)
    #                     for hit in resp['hits']['hits']:
    #                         suggestions.add(hit['_source']['title'])
    #                 except Exception:
    #                     continue
    #                 if len(suggestions) >= n:
    #                     break

    #     return list(suggestions)[:n]

    def suggest_queries(self, incomplete_query: str, n: int = 5) -> list:
        """
        Returns up to n suggested query completions based on the incomplete input.
        Tries prefix match on titles first; falls back to contextual highlights from body if needed.
        """
        suggestions = set()
        incomplete_query = incomplete_query.strip()
        if not incomplete_query:
            return []

        # Step 1: Try prefix match from title field
        query_title = {
            "query": {"prefix": {"title": incomplete_query.lower()}},
            "_source": ["title"],
            "size": n
        }
        for idx in ["docsbm25", "docstfidf"]:
            if self.es.indices.exists(index=idx):
                try:
                    resp = self.es.search(index=idx, body=query_title)
                    for hit in resp['hits']['hits']:
                        title = hit['_source'].get('title', '')
                        if title and title.lower().startswith(incomplete_query.lower()):
                            suggestions.add(title)
                except Exception as e:
                    print(f"Error during title suggestion: {e}")
                    continue
                if len(suggestions) >= n:
                    return list(suggestions)[:n]

        # Step 2: If needed, get suggestions from body highlights  
        if len(suggestions) < n:
            query_body = {
                "query": {
                    "match_phrase_prefix": {"body": incomplete_query.lower()}
                },
                "_source": ["body"],
                "size": n - len(suggestions),
                "highlight": {
                    "fields": {
                        "body": {
                            "fragment_size": 30,
                            "number_of_fragments": 1,
                            "no_match_size": 30
                        }
                    }
                }
            }
            for idx in ["docsbm25", "docstfidf"]:
                if self.es.indices.exists(index=idx):
                    try:
                        resp = self.es.search(index=idx, body=query_body)
                        for hit in resp['hits']['hits']:
                            # Use highlight text if available, fallback to first 10 words
                            highlight = hit.get('highlight', {}).get('body', [""])[0]
                            if highlight:
                                # Clean HTML tags, optional
                                highlight_clean = highlight.replace('<em>', '').replace('</em>', '')
                                suggestions.add(highlight_clean.strip())
                            else:
                                body = hit['_source'].get('body', '')
                                if body:
                                    snippet = ' '.join(body.split()[:10])
                                    suggestions.add(snippet)
                    except Exception as e:
                        print(f"Error during body suggestion: {e}")
                        continue
                    if len(suggestions) >= n:
                        break

        return list(suggestions)[:n]


