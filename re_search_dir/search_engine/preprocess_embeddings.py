"""
Vector Embedding Preprocessing for Query Expansion
Extracts terms from documents, generates embeddings, and stores them for fast retrieval.

Usage:
    # With bigrams (default)
    python preprocess_embeddings.py --use-bigrams
    
    # Without bigrams (faster)
    python preprocess_embeddings.py --no-bigrams
    
    # Limit number of documents
    python preprocess_embeddings.py --max-docs 1000
"""

import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
from typing import List, Dict, Tuple, Set
import nltk
from nltk.corpus import stopwords, wordnet
from sentence_transformers import SentenceTransformer
import torch
from tqdm import tqdm
from collections import Counter
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Ensure NLTK data is available
required_nltk_data = [
    ('tokenizers/punkt', 'punkt'),
    ('taggers/averaged_perceptron_tagger_eng', 'averaged_perceptron_tagger_eng'),
    ('corpora/stopwords', 'stopwords'),
    ('taggers/averaged_perceptron_tagger', 'averaged_perceptron_tagger'),
    ('corpora/wordnet', 'wordnet')
]

for path, name in required_nltk_data:
    try:
        nltk.data.find(path)
    except LookupError:
        logger.info(f"Downloading {name}...")
        nltk.download(name)


class TermEmbeddingPreprocessor:
    """
    Preprocesses documents to extract terms and generate embeddings.
    Supports both unigrams and bigrams.
    """
    
    def __init__(self, 
                 embedding_model_name: str = 'allenai/specter2_base',
                 output_dir: str = 'embeddings_cache',
                 use_gpu: bool = True):
        """
        Initialize the preprocessor.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Setup device
        if use_gpu and torch.cuda.is_available():
            self.device = 'cuda'
            logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            self.device = 'cpu'
            logger.info("Using CPU")
        
        # Load embedding model
        logger.info(f"Loading embedding model: {embedding_model_name}")
        self.embedding_model = SentenceTransformer(embedding_model_name, device=self.device)
        
        # Load stopwords
        self.stop_words = set(stopwords.words('english'))
        
        # Statistics
        self.stats = {
            'total_docs': 0,
            'total_unigrams': 0,
            'total_bigrams': 0,
            'unique_unigrams': 0,
            'unique_bigrams': 0
        }
    
    def extract_terms_from_text(self, 
                                text: str, 
                                use_bigrams: bool = True,
                                min_term_length: int = 3) -> Tuple[List[str], List[str]]:
        """
        Extract unigrams and optionally bigrams from text.

        """
        if not text.strip():
            return [], []
        
        # Tokenize
        tokens = nltk.word_tokenize(text.lower())
        
        # Filter tokens
        filtered_tokens = [
            t for t in tokens 
            if t.isalnum() 
            and t not in self.stop_words 
            and len(t) >= min_term_length
        ]
        
        if len(filtered_tokens) < 2:
            return [], []
        
        # POS tagging
        pos_tags = nltk.pos_tag(filtered_tokens)
        
        # Extract unigrams (nouns with length > 5)
        unigrams = [
            word for word, pos in pos_tags 
            if pos.startswith('NN') and len(word) > 5
        ]
        
        bigrams = []
        if use_bigrams:
            # Extract meaningful bigrams
            for i in range(len(pos_tags) - 1):
                word1, pos1 = pos_tags[i]
                word2, pos2 = pos_tags[i + 1]
                
                # Adjective + Noun or Noun + Noun patterns
                if ((pos1.startswith('JJ') and pos2.startswith('NN')) or
                    (pos1.startswith('NN') and pos2.startswith('NN'))):
                    bigrams.append(f"{word1} {word2}")
        
        return unigrams, bigrams
    
    def preprocess_documents(self,
                            docs_data: List[Dict],
                            use_bigrams: bool = True,
                            top_k_unigrams: int = 5000,
                            top_k_bigrams: int = 3000,
                            batch_size: int = 32) -> Tuple[Dict[str, np.ndarray], Dict]:
        """
        Extract terms from all documents and generate embeddings.
        """
        logger.info(f"Processing {len(docs_data)} documents...")
        self.stats['total_docs'] = len(docs_data)
        
        # Collect all terms with frequencies
        unigram_counter = Counter()
        bigram_counter = Counter()
        
        for doc in tqdm(docs_data, desc="Extracting terms", unit="doc"):
            # Extract text from title and abstract (body might be too long)
            title = doc.get('title', '')
            abstract = doc.get('abstract', '')
            body = doc.get('body', '')
            text = f"{title} {abstract} {body[:10000]}"  # Limit body length
            
            # Extract terms
            unigrams, bigrams = self.extract_terms_from_text(text, use_bigrams)
            
            unigram_counter.update(unigrams)
            if use_bigrams:
                bigram_counter.update(bigrams)
        
        # Get most common terms
        logger.info("Selecting top terms...")
        all_terms = []
        term_types = {}  # Track whether term is unigram or bigram
        term_frequencies = {}  # Store frequencies
        
        # Add top unigrams
        top_unigrams = [term for term, freq in unigram_counter.most_common(top_k_unigrams)]
        all_terms.extend(top_unigrams)
        for term in top_unigrams:
            term_types[term] = 'unigram'
            term_frequencies[term] = unigram_counter[term]
        
        self.stats['total_unigrams'] = sum(unigram_counter.values())
        self.stats['unique_unigrams'] = len(top_unigrams)
        
        # Add top bigrams if enabled
        if use_bigrams:
            top_bigrams = [term for term, freq in bigram_counter.most_common(top_k_bigrams)]
            all_terms.extend(top_bigrams)
            for term in top_bigrams:
                term_types[term] = 'bigram'
                term_frequencies[term] = bigram_counter[term]
            
            self.stats['total_bigrams'] = sum(bigram_counter.values())
            self.stats['unique_bigrams'] = len(top_bigrams)
        
        logger.info(f"Total unique terms to embed: {len(all_terms)}")
        logger.info(f"  - Unigrams: {self.stats['unique_unigrams']}")
        if use_bigrams:
            logger.info(f"  - Bigrams: {self.stats['unique_bigrams']}")
        
        # Generate embeddings in batches
        logger.info("Generating embeddings...")
        embeddings = []
        
        for i in tqdm(range(0, len(all_terms), batch_size), 
                     desc="Embedding batches", 
                     unit="batch"):
            batch_terms = all_terms[i:i + batch_size]
            batch_embeddings = self.embedding_model.encode(
                batch_terms, 
                convert_to_tensor=False,
                show_progress_bar=False
            )
            embeddings.append(batch_embeddings)
        
        # Concatenate all embeddings
        all_embeddings = np.vstack(embeddings)
        
        # Create term -> embedding mapping
        term_embedding_map = {
            term: all_embeddings[i] 
            for i, term in enumerate(all_terms)
        }
        
        # Store metadata
        metadata = {
            'terms': all_terms,
            'term_types': term_types,
            'term_frequencies': term_frequencies,
            'stats': self.stats,
            'embedding_dim': self.embedding_model.get_sentence_embedding_dimension(),
            'total_terms': len(all_terms),
            'model_name': 'allenai/specter2_base'
        }
        
        return term_embedding_map, metadata
    
    def save_embeddings(self, 
                       term_embedding_map: Dict[str, np.ndarray],
                       metadata: Dict,
                       prefix: str = 'default'):
        """
        Save embeddings and metadata to disk.
        """
        # Save embeddings as numpy arrays (more efficient)
        terms = list(term_embedding_map.keys())
        embeddings_file = self.output_dir / f'{prefix}_embeddings.npz'
        # embeddings_array = np.array([term_embedding_map[term] for term in terms])
        
        # np.savez_compressed(
        #     embeddings_file,
        #     embeddings=embeddings_array,
        #     terms=np.array(terms, dtype=object)
        # )
        # logger.info(f"Saved embeddings to {embeddings_file}")
        
        # Save metadata as JSON
        metadata_file = self.output_dir / f'{prefix}_metadata.json'
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Saved metadata to {metadata_file}")
        
        # Save term mapping as pickle for fast loading
        mapping_file = self.output_dir / f'{prefix}_term_map.pkl'
        with open(mapping_file, 'wb') as f:
            pickle.dump(term_embedding_map, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(f"Saved term mapping to {mapping_file}")
        
        # Print statistics
        logger.info("\n=== Preprocessing Statistics ===")
        for key, value in self.stats.items():
            logger.info(f"{key}: {value:,}")
        
        # Print file sizes
        logger.info("\n=== File Sizes ===")
        if embeddings_file.exists():
            size_mb = embeddings_file.stat().st_size / (1024 * 1024)
            logger.info(f"{embeddings_file.name}: {size_mb:.2f} MB")
        for file in [embeddings_file, metadata_file, mapping_file]:
            size_mb = file.stat().st_size / (1024 * 1024)
            logger.info(f"{file.name}: {size_mb:.2f} MB")
    
    @staticmethod
    def load_embeddings(output_dir: str = 'embeddings_cache', 
                       prefix: str = 'default') -> Tuple[Dict[str, np.ndarray], Dict]:
        """
        Load preprocessed embeddings from disk.
        """
        output_path = Path(output_dir)
        
        # Load from pickle (fastest)
        mapping_file = output_path / f'{prefix}_term_map.pkl'
        logger.info(f"Loading term embeddings from {mapping_file}...")
        with open(mapping_file, 'rb') as f:
            term_embedding_map = pickle.load(f)
        
        # Load metadata
        metadata_file = output_path / f'{prefix}_metadata.json'
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        logger.info(f"Loaded {len(term_embedding_map)} term embeddings")
        return term_embedding_map, metadata


def main():
    """Main preprocessing pipeline"""
    
    # Import utility function
    from utils import get_docs_dict
    
    # Load documents
    max_docs = None
    output_dir = 'embeddings_cache'

    use_bigrams = False
    top_unigrams = None
    top_bigrams = 3000
    batch_size = 32
    prefix = 'arxiv'
    try:
        data = pd.read_csv("../arXiv-DataFrame.csv",index_col=0)
        data_cs = data[data["Primary Category"].apply(lambda x:x[:2])=="cs"]
    except Exception as e:
        logger.error(f"Error loading arXiv-DataFrame.csv: {e}")
        logger.error("Make sure arXiv-DataFrame.csv is located in the parent directory")
        print("Actual path to arXiv-DataFrame.csv from preprocess_embeddings.py is ./arXiv-DataFrame.csv")

    logger.info(f"Loading documents ...")
    try:
        docs_data = get_docs_dict(directory="../preprocessed_docs", max_docs=max_docs,df=data_cs)
    except Exception as e:
        logger.error(f"Error loading documents: {e}")
        logger.error(f"Check utils.py for correct path to arXiv-DataFrame.csv - it is actually ./arXiv-DataFrame.csv from preprocess_embeddings.py")
        return
    logger.info(f"Loaded {len(docs_data)} documents")
    
    # Initialize preprocessor
    preprocessor = TermEmbeddingPreprocessor(output_dir=output_dir)


    
    # Preprocess and generate embeddings
    term_embedding_map, metadata = preprocessor.preprocess_documents(
        docs_data=docs_data,
        use_bigrams=use_bigrams,
        top_k_unigrams=top_unigrams,
        top_k_bigrams=top_bigrams,
        batch_size=batch_size
    )
    
    # Save to disk
    preprocessor.save_embeddings(term_embedding_map, metadata, prefix=prefix)
    
    logger.info("\nPreprocessing complete!")
    logger.info(f"Files saved in: {output_dir}/")
    logger.info(f"  - {prefix}_embeddings.npz")
    logger.info(f"  - {prefix}_metadata.json")
    logger.info(f"  - {prefix}_term_map.pkl")
    logger.info("\nTo use in your search model, load with:")
    logger.info(f"  from preprocess_embeddings import TermEmbeddingPreprocessor")
    logger.info(f"  term_map, metadata = TermEmbeddingPreprocessor.load_embeddings('{output_dir}', '{prefix}')")

if __name__ == '__main__':
    main()
