"""
Django management command to compute SPECTER2 document embeddings and bulk-index
CS arXiv papers into Elasticsearch (`docsbm25` with HNSW dense_vector + `docstfidf`).

Usage:
    python manage.py index_papers
    python manage.py index_papers --recreate --batch-size 128
    python manage.py index_papers --max-docs 500 --recreate
"""

from __future__ import annotations

import json
from pathlib import Path
import time

from django.core.management.base import BaseCommand
import numpy as np
import pandas as pd
from tqdm import tqdm

from search_engine.es_model import PROJECT_ROOT, docSearchModel
from search_engine.utils import get_docs_dict


class Command(BaseCommand):
    help = "Bulk-index CS arXiv papers (with SPECTER2 dense vectors) into Elasticsearch."

    def add_arguments(self, parser):
        parser.add_argument(
            "--recreate",
            action="store_true",
            help="Delete existing indices before creating and indexing.",
        )
        parser.add_argument(
            "--max-docs",
            type=int,
            default=None,
            help="Limit number of documents to index (useful for quick smoke tests).",
        )
        parser.add_argument(
            "--batch-size",
            type=int,
            default=128,
            help="Batch size for GPU/CPU document embedding.",
        )
        parser.add_argument(
            "--bulk-chunk",
            type=int,
            default=200,
            help="Chunk size for Elasticsearch bulk API.",
        )
        parser.add_argument(
            "--skip-embeddings",
            action="store_true",
            help="Skip dense vector computation (lexical-only indexing).",
        )
        parser.add_argument(
            "--indices",
            nargs="+",
            default=["docsbm25", "docstfidf"],
            help="Indices to populate (default: docsbm25 docstfidf).",
        )

    def handle(self, *args, **options):
        t0 = time.perf_counter()
        recreate: bool = options["recreate"]
        max_docs = options["max_docs"]
        batch_size: int = options["batch_size"]
        bulk_chunk: int = options["bulk_chunk"]
        skip_embeddings: bool = options["skip_embeddings"]
        indices = options["indices"]

        csv_path = PROJECT_ROOT / "arXiv-DataFrame.csv"
        docs_dir = PROJECT_ROOT / "preprocessed_docs"
        emb_dir = PROJECT_ROOT / "embeddings"
        emb_dir.mkdir(exist_ok=True)
        emb_cache_path = emb_dir / "doc_embeddings_specter2.npy"
        ids_cache_path = emb_dir / "doc_ids_specter2.json"

        if not csv_path.exists():
            self.stderr.write(self.style.ERROR(f"Dataset CSV not found: {csv_path}"))
            return

        self.stdout.write("Loading arXiv CS metadata and preprocessed documents...")
        df = pd.read_csv(csv_path, index_col=0)
        df_cs = df[df["Primary Category"].apply(lambda x: str(x)[:2]) == "cs"]

        if docs_dir.exists() and any(docs_dir.iterdir()):
            docs_data = get_docs_dict(directory=str(docs_dir), max_docs=max_docs, df=df_cs)
        else:
            self.stdout.write(
                self.style.WARNING(
                    f"'{docs_dir}' not found; falling back to title + abstract from arXiv-DataFrame.csv"
                )
            )
            subset = df_cs.iloc[:max_docs] if max_docs else df_cs
            docs_data = [
                {
                    "id": str(row["id"]),
                    "title": str(row["Title"]),
                    "author": str(row["Author"]),
                    "abstract": str(row["Summary"]),
                    "body": str(row["Summary"]),
                    "link": str(row["Link"]),
                    "category": str(row.get("Primary Category", "cs")),
                }
                for _, row in subset.iterrows()
            ]

        self.stdout.write(self.style.SUCCESS(f"Loaded {len(docs_data)} CS arXiv papers."))

        es_model = docSearchModel(load_embedding_model=not skip_embeddings)

        embeddings = None
        if not skip_embeddings:
            doc_ids = [d["id"] for d in docs_data]
            if emb_cache_path.exists() and ids_cache_path.exists():
                cached_ids = json.loads(ids_cache_path.read_text())
                if cached_ids == doc_ids:
                    self.stdout.write(f"Loaded cached document embeddings from {emb_cache_path}")
                    embeddings = np.load(emb_cache_path)

            if embeddings is None:
                self.stdout.write(
                    f"Computing SPECTER2 embeddings for {len(docs_data)} papers "
                    f"(device={es_model.device}, batch_size={batch_size})..."
                )
                texts = [f"{d['title']}. {d['abstract']}" for d in docs_data]
                chunks = []
                for start in tqdm(range(0, len(texts), batch_size), desc="Embedding papers", unit="batch"):
                    batch = texts[start : start + batch_size]
                    vecs = es_model.embedding_model.encode(
                        batch,
                        convert_to_tensor=False,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    )
                    chunks.append(np.asarray(vecs, dtype=np.float32))
                embeddings = np.vstack(chunks)
                np.save(emb_cache_path, embeddings)
                ids_cache_path.write_text(json.dumps(doc_ids))
                self.stdout.write(self.style.SUCCESS(f"Saved embeddings cache to {emb_cache_path}"))

        for index_name in indices:
            if recreate and es_model.es.indices.exists(index=index_name):
                es_model.es.indices.delete(index=index_name)
                self.stdout.write(f"Deleted existing index '{index_name}'")

            include_vectors = (index_name == "docsbm25") and (embeddings is not None)
            es_model.create_index(index_name, include_vectors=include_vectors)
            success, errs = es_model.index_docs_bulk(
                index_name,
                docs_data,
                embeddings=embeddings if include_vectors else None,
                chunk_size=bulk_chunk,
            )
            self.stdout.write(
                self.style.SUCCESS(f"Index '{index_name}': {success} indexed, {errs} errors.")
            )

        elapsed = time.perf_counter() - t0
        self.stdout.write(self.style.SUCCESS(f"Done in {elapsed:.1f}s."))
