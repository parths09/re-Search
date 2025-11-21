
from typing import List, Dict
from elasticsearch import Elasticsearch
from dotenv import load_dotenv
import logging
from tqdm import tqdm

from .bool_query_parser import parse_boolean_query_final
from .fast_query_expansion import FastQueryExpander

from sentence_transformers import SentenceTransformer
import torch
from sklearn.metrics.pairwise import cosine_similarity

import nltk
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    
try:
    nltk.data.find('taggers/averaged_perceptron_tagger_eng')
except LookupError:
    nltk.download('averaged_perceptron_tagger_eng')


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
        
        try:
            
            self.query_expander = FastQueryExpander(
                embedding_model=self.embedding_model,
                cache_dir='../embeddings',
                cache_prefix='arxiv'
            )
            logger.info("Fast query expansion enabled")

        except Exception as e:
            logger.warning(f"Could not load precomputed embeddings: {e}")
            logger.warning("Falling back to original query expansion")
            self.query_expander = None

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
                        },
                        "trigram_analyzer": {
                            "type": "custom",
                            "tokenizer": "standard",
                            "filter": [
                                "lowercase",
                                "shingle_filter"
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
                        },
                        "shingle_filter": {
                            "type": "shingle",
                            "min_shingle_size": 3,
                            "max_shingle_size": 3
                        }
                    }
                }
            },
            "mappings": {
                "properties": {
                    "id": {"type": "text"},
                    "title": {"type": "text"}, 
                    "title_suggest": {"type":"completion"}, # suggestion for title
                    "author": {"type": "text"},
                    "abstract": {"type": "text", "analyzer": "custom_english_analyzer", "term_vector": "with_positions_offsets"},
                    "abstract_suggest": {"type": "completion"}, # suggestion for abstract
                    "body": {"type": "text", "analyzer": "custom_english_analyzer", "term_vector": "with_positions_offsets"},
                    "auto_corrections":{"type":"text","fields":{"trigram":{"type":"text","analyzer":"trigram_analyzer"}}},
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
            doc["title_suggest"] = doc.get("title", "") # Add completion suggest field for title
            doc["abstract_suggest"] = doc.get("abstract", "") # Add completion suggest field for abstract
            doc["auto_corrections"] =  (doc.get("title", "") + doc.get("author", "") + doc.get("abstract", "")).strip() # Field for autocorrection
            self.es.index(
                index=index_name,
                id=i+1,
                body=doc

            )
        self.es.indices.refresh(index=index_name)
        logger.info(f"Indexed {len(docs_data)} docs into {index_name}")

    def suggest_correction(self, query:str, index_name:str)->dict:
        """Returns suggested correction for query"""
        suggested_body ={
            "suggest":{
                "text":query,

                "term_suggestion": {
                    "term": {
                        "field": "auto_corrections",
                        "suggest_mode": "missing",
                        "max_edits": 2,
                        "prefix_length": 1,
                        "min_word_length": 4,
                        "min_doc_freq": 1,
                        "size": 1
                    },                 
                },

                "phrase_suggestion":{
                    "phrase":{
                        "field":"auto_corrections.trigram",
                        "size":1,
                        "gram_size":3,
                        "confidence":0.5,
                        "max_errors":4.0,
                        "direct_generator":[{
                            "field":"title",
                            "suggest_mode":"always", # 'popular' , 'always'
                            "min_word_length":3, # skip short words
                            "min_doc_freq":1,
                            'max_term_freq':10, # ignore very common terms
                            #prefix_length":1 # number of initial characters that will not be corrected

                        }],                    
                        "collate": {                  # verify suggestion works
                            "query": {
                                "source": {
                                    "match": {
                                        "body": "{{suggestion}}"
                                    }
                                }
                            },
                            "prune": True
                            }
                    }
                }
            }
        }
        try:
            corrections = {}
            response=self.es.search(index=index_name,body=suggested_body)
            # check phrase suggestions first
            phrase_suggestions=response['suggest']['phrase_suggestion'][0]['options']

            threshold = 0.01
            if phrase_suggestions and phrase_suggestions[0]['score']>threshold:
                return phrase_suggestions[0]['text']

            # if phrase_suggestions:
            #     corrections['phrase']=phrase_suggestions[0]['text']
            # then check term suggestions
            
            term_suggestions=response['suggest']['term_suggestion']
            # build from term suggestions
            corrected_terms=[]
            for term in term_suggestions:
                if term['options']:
                    corrected_terms.append(term['options'][0]['text'])
                else:
                    corrected_terms.append(term['text'])
            corrected_query=' '.join(corrected_terms)
            corrections['term']=corrected_query
            return corrected_query 
            # return corrections
        except Exception as e:
            logger.error(f"Error in suggestion: {e}")
            return {}

    def query_data_bm25(self, q: str, q_num: int = 10,expansion: int = 0) -> List[Dict]:
        
        """Query BM25 index"""

        # corrected_query=self.suggest_correction(q,'docsbm25')
        # if corrected_query!=q:
        #     print(f"Did you mean: {corrected_query}?")
        #     change = False #ask user for confirmation
        #     while True:
        #         user_input = input("Type 'y' to accept, 'n' to keep original query: ").strip().lower()
        #         if user_input == 'y':
        #             change = True
        #             break
        #         elif user_input == 'n':
        #             break
        #         else:
        #             print("Invalid input. Please type 'y' or 'n'.")
        #     if change:
        #         q=corrected_query
        # print(q)
        # corrected_query=self.suggest_correction(q,'docsbm25')
        # if corrected_query['phrase'] !=q and corrected_query['term']!=q:
        #     print(f"Did you mean: {corrected_query}?")
        #     print("1. Accept phrase correction")
        #     print("2. Accept term correction")
        #     print("3. Keep original query")
        #     try:
        #         choices = int(input("Enter your choice (1-3): ").strip())
        #         if choices == 1:
        #             q = corrected_query['phrase']
        #         elif choices == 2:
        #             q = corrected_query['term']
        #         elif choices == 3:
        #             pass
        #         else:
        #             print("Invalid choice. Keeping original query.")
        #     except Exception as e:
        #         print(f"Invalid input ({e}). Keeping original query.")

        results=[]
        if expansion==0:
            results = self._query_index('docsbm25', q, q_num)

        if expansion==1: #Only synonyms
                print("Expanding query...",end='\r')
                expanded_query = self.query_expansion_synonyms(q, k=3)
                print("Expanded query:", expanded_query)
                results = self._query_index('docsbm25', q, q_num,expanded_query=expanded_query)
                return results

        if expansion==2 or not results:# embedding or no results(fallback)
             print("Expanding query...",end='\r')
             expanded_query = self.query_expansion_embedding(q, k=5,index_name='docsbm25')
             print("Expanded query:", expanded_query)
             results = self._query_index('docsbm25', q, q_num,expanded_query=expanded_query)
        return results

    def query_data_tfidf(self, q: str, q_num: int = 10,expansion: int = 0 ) -> List[Dict]:
        """Query TF-IDF index"""

        # corrected_query=self.suggest_correction(q,'docstfidf')
        # if corrected_query!=q:
        #     print(f"Did you mean: {corrected_query}?")
        #     change = False #ask user for confirmation
        #     while True:
        #         user_input = input("Type 'y' to accept, 'n' to keep original query: ").strip().lower()
        #         if user_input == 'y':
        #             change = True
        #             break
        #         elif user_input == 'n':
        #             break
        #         else:
        #             print("Invalid input. Please type 'y' or 'n'.")

        #             choice = input("Enter your choice (1-6): ").strip()
        #     if change:
        #         q=corrected_query

        results=[]
        if expansion==0:
            results = self._query_index('docstfidf', q, q_num)
        if expansion==1: #Only synonyms
                print("Expanding query...",end='\r')
                expanded_query = self.query_expansion_synonyms(q, k=3)
                print("Expanded query:", expanded_query)
                results = self._query_index('docstfidf', q, q_num,expanded_query=expanded_query)
                return results
        if expansion==2 or not results:# embedding or no results(fallback)
             print("Expanding query...",end='\r')
             expanded_query = self.query_expansion_embedding(q, k=5 ,index_name='docstfidf')
             print("Expanded query:", expanded_query)
             results = self._query_index('docstfidf', q, q_num,expanded_query=expanded_query)
        return results

    
    def query_data_field_search(self, t: str, b: str, a: str,model_:str, q_num: int = 10,expansion:int = 0) -> List[Dict]:
        #t - title, b - body, a - author
        if model_=='BM25':
            return self._query_index_field('docsbm25', t, b, a, q_num,expansion)
        else:
            return self._query_index_field('docstfidf', t, b, a, q_num,expansion)
        
    def query_data_bool(self, q: str, model:str, q_num: int = 10) -> List[Dict]:
        bool_query=parse_boolean_query_final(q)
        search_body = {
            "query": bool_query,
            "highlight": {
                "require_field_match": False,
                "fields": {
                    "body": {
                        "fragment_size": 500,
                        "number_of_fragments": 1,
                        "no_match_size": 500,
                        "pre_tags" : ["<b>"], "post_tags" : ["</b>"] 
                    },
                    "abstract": {
                        "fragment_size": 500,
                        "number_of_fragments": 1,
                        "no_match_size": 500,
                        "pre_tags" : ["<b>"], "post_tags" : ["</b>"] 
                    }
                }
            }
        }
        if model=='BM25':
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

    def _query_index(self, index_name: str, query: str, size: int,expanded_query:str ="") -> List[Dict]:
        """Generic method to query any index"""
        search_body = {
            "query": {
                "bool": {
                    "should": [
                        {"match": {"title": {"boost": 4, "query": query}}},
                        {"match": {"body": {"boost": 2, "query": query,"analyzer": "custom_english_analyzer"}}},
                        {"match": {"body": {"boost": 1.75, "query": expanded_query,"analyzer": "custom_english_analyzer"}}}
                        # {"match": {"body": {"boost": 2, "query": query}}}
                    ]
                }
            },
            "highlight": {
                "require_field_match": False,
                "fields": {
                    "body": {
                        "fragment_size": 500,
                        "number_of_fragments": 1,
                        "no_match_size": 500,
                        "pre_tags" : ["<b>"], "post_tags" : ["</b>"] 
                    },
                    "abstract": {
                        "fragment_size": 500,
                        "number_of_fragments": 1,
                        "no_match_size": 500,
                        "pre_tags" : ["<b>"], "post_tags" : ["</b>"] 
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
                "require_field_match": False,
                "fields": {
                    "body": {
                        "fragment_size": 500,
                        "number_of_fragments": 1,
                        "no_match_size": 500,
                        "pre_tags" : ["<b>"], "post_tags" : ["</b>"] 
                    },
                    "abstract": {
                        "fragment_size": 500,
                        "number_of_fragments": 1,
                        "no_match_size": 500,
                        "pre_tags" : ["<b>"], "post_tags" : ["</b>"] 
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
        
    def _query_index_field(self, index_name: str, title: str, body: str, author: str, size: int,expansion:int = 0) -> List[Dict]:
        """Generic method to query any index"""
        title_w=0
        body_w=0
        author_w=0
        expanded_body_w=0
        expanded_body=""
        if title!="":
            title_w=100
        if body!="":
            if expansion==1:
                expanded_body=self.query_expansion_synonyms(query=body,k=3,index_name=index_name)
                expanded_body_w=50
            if expansion==2:
                expanded_body = self.query_expansion_embedding(query=body,k=5,index_name=index_name)
                expanded_body_w=50
            body_w=100
        if author!="":
            author_w=100


        search_body = {
            "query": {
                "bool": {
                    "should": [
                        {"match": {"title": {"boost": title_w, "query": title,"analyzer": "custom_author_analyzer"}}},
                        {"match": {"body": {"boost": body_w, "query": body,"analyzer": "custom_english_analyzer"}}},
                        {"match": {"author": {"boost": author_w, "query": author,"analyzer": "custom_author_analyzer"}}},
                        {"match": {"body": {"boost": expanded_body_w, "query": expanded_body,"analyzer": "custom_english_analyzer"}}}
                        
                    ]
                }
            },
            "highlight": {
                "require_field_match": False,
                "fields": {
                    "body": {
                        "fragment_size": 500,
                        "number_of_fragments": 1,
                        "no_match_size": 500,
                        "pre_tags" : ["<b>"], "post_tags" : ["</b>"] 
                    },
                    "abstract": {
                        "fragment_size": 500,
                        "number_of_fragments": 1,
                        "no_match_size": 500,
                        "pre_tags" : ["<b>"], "post_tags" : ["</b>"] 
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

    #query expansion using embeddings - load precomputed embeddings if available
    def query_expansion_embedding(self, query: str, index_name: str, k: int = 3) -> str:
        """Expand query using precomputed embeddings (fast) or fallback to original."""
    
        if hasattr(self, 'query_expander') and self.query_expander is not None:
            try:
                logger.info("Using fast query expansion with precomputed embeddings")
                return self.query_expander.expand_query_fast(
                    query=query, 
                    k=k, 
                    similarity_threshold=0.75,
                )
            except Exception as e:
                logger.warning(f"Fast expansion failed: {e}, falling back to original")

        logger.info("Using original document-based expansion")
        return self.fallback_query_expansion_embedding(query, index_name, k)
    
    # Fallback to original method
    def fallback_query_expansion_embedding(self, query: str, index_name: str, k: int = 3) -> str:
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
    
    def suggest_queries(self, incomplete_query: str, n: int = 5) -> list:
        """
        Returns up to n suggestions using Elasticsearch Completion Suggester on title_suggest field.
        """
        if not incomplete_query.strip():
            return []

        suggest_body_title = {
            "suggest": {
                "title-suggest": {
                    "prefix": incomplete_query,
                    "completion": {
                        "field": "title_suggest",
                        "fuzzy": {
                            "fuzziness": "auto"
                        },
                        "size": n
                    }
                }
            }
        }

        suggestions = set()
        for idx in ["docsbm25", "docstfidf"]:
            if self.es.indices.exists(index=idx):
                try:
                    response = self.es.search(index=idx, body=suggest_body_title)
                    options = response['suggest']['title-suggest'][0].get('options', [])
                    for opt in options:
                        suggestions.add(opt['text'])
                except Exception as e:
                    print(f"Error during title completion suggest: {e}")
                    continue
                if len(suggestions) >= n:
                    break

        if(len(suggestions)<n):
            suggest_body_abstract = {
                "suggest": {
                    "abstract-suggest": {
                        "prefix": incomplete_query,
                        "completion": {
                            "field": "abstract_suggest",
                            "fuzzy": {
                                "fuzziness": "auto"
                            },
                            "size": n-len(suggestions)
                        }
                    }
                }
            }

            for idx in ["docsbm25", "docstfidf"]:
                if self.es.indices.exists(index=idx):
                    try:
                        response = self.es.search(index=idx, body=suggest_body_abstract)
                        options = response['suggest']['abstract-suggest'][0].get('options', [])
                        for opt in options:
                            suggestions.add(opt['text'])
                    except Exception as e:
                        print(f"Error during abstract completion suggest: {e}")
                        continue
                    if len(suggestions) >= n:
                        break

        return list(suggestions)[:n]
    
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