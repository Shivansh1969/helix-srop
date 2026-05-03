"""
Singleton handles to the Chroma collection and the embedder.

Both are expensive to construct: the Chroma client opens persistent
files; the embedder loads ~90MB of weights. By lazy-initialising both
and caching them at module level, every call to search_docs() reuses
the same instances for the lifetime of the process.

Constants live here (not in ingest.py) so the writer and reader can't
drift apart on collection name, embedder model, or distance metric.
"""
from __future__ import annotations

import chromadb
from chromadb.api.models.Collection import Collection
from sentence_transformers import SentenceTransformer

from app.settings import settings


COLLECTION_NAME = "helix_docs"
EMBEDDER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_embedder: SentenceTransformer | None = None
_collection: Collection | None = None


def get_embedder() -> SentenceTransformer:
    """Lazy-load the sentence-transformers model. One instance per process."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDER_MODEL)
    return _embedder


def get_collection() -> Collection:
    """Lazy-open the Chroma collection. One handle per process."""
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        _collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection