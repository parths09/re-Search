"""
Updated Query Expansion Module using Precomputed Embeddings

This module integrates with precomputed term embeddings for fast query expansion.
"""

import os
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import logging
from typing import List, Tuple, Dict
import pickle
import json
from pathlib import Path

logger = logging.getLogger(__name__)


class FastQueryExpander:
    """
    Fast query expansion using precomputed term embeddings.
    """
    
    def __init__(self, 
                 embedding_model,
                 term_embedding_map=None,
                 metadata=None,
                 cache_dir='embeddings',
                 cache_prefix='arxiv'):
        
        """Initialize the query expander."""

        self.embedding_model = embedding_model
        
        # Load precomputed embeddings if not provided
        if term_embedding_map is None:
            logger.info("Loading precomputed term embeddings...")
            self.term_embedding_map, self.metadata = self.load_embeddings(
                output_dir=cache_dir,
                prefix=cache_prefix
            )
        else:
            self.term_embedding_map = term_embedding_map
            self.metadata = metadata
        
        # Create arrays for efficient similarity computation
        self.terms_list = list(self.term_embedding_map.keys())
        self.embeddings_array = np.array([
            self.term_embedding_map[term] for term in self.terms_list
        ])
        
        logger.info(f"Loaded {len(self.terms_list)} precomputed term embeddings")
    
    @staticmethod

    def load_embeddings(output_dir: str = 'embeddings', 
                       prefix: str = 'default') -> Tuple[Dict[str, np.ndarray], Dict]:
        """
        Load preprocessed embeddings from disk.
        """
        output_path = output_dir
        # output_path = Path(output_dir)

        # Load from pickle (fastest)


        # path = os.getcwd()
        # mapping_file = os.path.join(path, output_dir, f'{prefix}_term_map.pkl')
        # if not os.path.exists(mapping_file):
        #     raise FileNotFoundError(f"Term mapping file not found: {mapping_file}")
        # logger.info(f"Loading term embeddings from {mapping_file}...")

        mapping_file = output_path + f'/{prefix}_term_map.pkl'
        with open(mapping_file, 'rb') as f:
            term_embedding_map = pickle.load(f)
        
        # Load metadata
        metadata_file =output_path + f'/{prefix}_metadata.json'
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        logger.info(f"Loaded {len(term_embedding_map)} term embeddings")
        return term_embedding_map, metadata

    
    def expand_query_fast(self, 
                         query: str, 
                         k: int = 5,
                         similarity_threshold: float = 0.65) -> str:
        """Expand query using precomputed embeddings (MUCH faster than original)."""
        logger.info(f"Expanding query: '{query}'")
        
        # Encode query
        query_embedding = self.embedding_model.encode(query, convert_to_tensor=False)
        
        # Compute similarities with all precomputed terms at once
        similarities = cosine_similarity(query_embedding.reshape(1, -1), self.embeddings_array)[0]
        
        query_lower = query.lower()
        query_tokens = set(query_lower.split())
        
        candidates = []
        for i, (term, sim) in enumerate(zip(self.terms_list, similarities)):
            # Skip if overlaps with query
            term_tokens = set(term.lower().split())
            if query_tokens & term_tokens:
                continue
            
            # Skip if below threshold
            if sim < similarity_threshold:
                continue
            
            candidates.append((term, sim))
        
        # Sort by similarity and take top k
        candidates.sort(key=lambda x: x[1], reverse=True)
        top_terms = [term for term, _ in candidates[:k]]
        
        if not top_terms:
            logger.info("No valid expansion terms found")
            return query
        
        # Build expanded query
        print(f"Expansion terms added: {top_terms}")
        expanded_query = query + " " + " ".join(top_terms)
        
        return expanded_query
    
    def get_term_info(self, term: str) -> dict:
        """Get information about a specific term."""
        if term not in self.term_embedding_map:
            return None
        
        return {
            'term': term,
            'type': self.metadata['term_types'].get(term, 'unknown'),
            'frequency': self.metadata['term_frequencies'].get(term, 0),
            'embedding_dim': len(self.term_embedding_map[term])
        }
    
    def find_similar_terms(self, term: str, k: int = 10) -> List[Tuple[str, float]]:

        if term not in self.term_embedding_map:
            logger.warning(f"Term '{term}' not found in precomputed embeddings")
            return []
        
        term_embedding = self.term_embedding_map[term]
        
        # Compute similarities
        similarities = cosine_similarity(
            term_embedding.reshape(1, -1),
            self.embeddings_array
        )[0]
        
        # Get top k (excluding the term itself)
        term_idx = self.terms_list.index(term)
        similarities[term_idx] = -1  # Exclude self
        
        top_indices = np.argsort(similarities)[-k:][::-1]
        
        return [(self.terms_list[i], similarities[i]) for i in top_indices]


# Quick example/test function
def test_fast_expansion():
    """Test the fast query expansion."""
    from sentence_transformers import SentenceTransformer
    import torch
    
    # Load model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    embedding_model = SentenceTransformer('allenai/specter2_base', device=device)
    
    # Initialize expander
    expander = FastQueryExpander(
        embedding_model=embedding_model,
        cache_dir='embeddings',
        cache_prefix='arxiv'
    )
    
    # Test queries
    test_queries = [
        "machine learning",
        "neural networks",
        "natural language processing",
        "computer vision"
    ]
    
    print("\n=== Testing Fast Query Expansion ===\n")
    for query in test_queries:
        expanded = expander.expand_query_fast(query, k=5)
        print(f"Original: {query}")
        print(f"Expanded: {expanded}\n")


if __name__ == '__main__':
    test_fast_expansion()
