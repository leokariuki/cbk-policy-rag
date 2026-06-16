"""Build and persist the Chroma vector index from corpus.jsonl.

The core idea: turn each chunk's text into a vector of ~384 numbers where
"similar meaning" = "nearby in vector space". Once indexed, finding the most
relevant chunks for a query is just finding the nearest vectors — an operation
Chroma does in milliseconds over hundreds of thousands of chunks.

Why sentence-transformers/all-MiniLM-L6-v2?
  - Runs entirely locally (zero cost, zero network after first download)
  - 384-dim output: fast to compute, small to store, good quality
  - Trained on semantic similarity tasks — exactly what retrieval needs
  - ~22MB on disk; downloads once, cached in ~/.cache/huggingface/

Why Chroma?
  - Local, file-backed vector store — no server to run, data stays on your machine
  - Stores vectors + arbitrary metadata together, so retrieve() returns chunks
    with their source_id/title/page_number already attached
  - Persistent: build once, query forever (unless corpus changes)
"""
from __future__ import annotations

import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from config import CHROMA_DIR, CORPUS, EMBED_MODEL

COLLECTION_NAME = "cbk_corpus"


def _load_corpus(corpus_path: Path) -> list[dict]:
    with corpus_path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_index(force: bool = False) -> chromadb.Collection:
    """Embed all chunks from corpus.jsonl and persist them in Chroma.

    Idempotent when force=False: if the collection already has documents, skip
    re-embedding (expensive). Pass force=True after re-running M1 to rebuild.
    """
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    if force:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        # cosine distance: measures angle between vectors, not magnitude.
        # Better than L2 for text embeddings because sentence length shouldn't
        # affect similarity scores.
        metadata={"hnsw:space": "cosine"},
    )

    if collection.count() > 0 and not force:
        print(f"  Index already has {collection.count()} chunks — skipping re-embed.")
        print("  (Pass force=True or --force to rebuild from scratch.)")
        return collection

    chunks = _load_corpus(CORPUS)
    print(f"  Loading embedding model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)

    print(f"  Embedding {len(chunks)} chunks ...")
    texts = [c["text"] for c in chunks]
    # batch_size=64 is a sweet spot for MiniLM on CPU: fast without OOM.
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True)

    # Chroma add() expects parallel lists. We store each chunk's full metadata
    # so retrieve() can return it without a second lookup.
    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        embeddings=embeddings.tolist(),
        documents=texts,
        metadatas=[
            {
                "source_id":   c["source_id"],
                "title":       c["title"],
                "year":        c["year"],
                "category":    c["category"],
                "page_number": c["page_number"],
            }
            for c in chunks
        ],
    )
    print(f"  Indexed {collection.count()} chunks -> {CHROMA_DIR}")
    return collection


def get_collection() -> chromadb.Collection:
    """Open the existing Chroma collection (no re-embedding)."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection(COLLECTION_NAME)
