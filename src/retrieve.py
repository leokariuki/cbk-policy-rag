"""Dense retrieval: embed a query and return the top-k most similar chunks.

This is the "naive baseline" the spec requires — pure dense (semantic) search.
M5 will add BM25 (keyword) retrieval and a cross-encoder reranker on top of
this. We must keep this module unchanged so M4's baseline metrics are stable.
"""
from __future__ import annotations

from dataclasses import dataclass

from sentence_transformers import SentenceTransformer

from config import EMBED_MODEL, RETRIEVE_K
from src.embed import get_collection

# Module-level singletons: loading the model takes ~1s; don't reload per query.
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


@dataclass
class Chunk:
    """One retrieved chunk, with score and full provenance metadata."""
    chunk_id: str
    source_id: str
    title: str
    year: str
    category: str
    page_number: int
    text: str
    score: float          # cosine similarity in [0, 1]; higher = more relevant

    def citation(self) -> str:
        """Human-readable citation string for use in prompts and UI."""
        return f"{self.title}, p. {self.page_number}"


def retrieve(query: str, k: int = RETRIEVE_K) -> list[Chunk]:
    """Embed query and return the k most similar chunks from the index.

    This is the function every downstream stage calls (eval harness, generator,
    Streamlit UI). Its signature is the stable contract for the whole pipeline.
    """
    model = _get_model()
    collection = get_collection()

    query_embedding = model.encode([query])[0].tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    chunks: list[Chunk] = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        # Chroma returns cosine *distance* (0=identical, 2=opposite).
        # Convert to similarity so higher is always better, matching eval conventions.
        similarity = 1.0 - dist / 2.0
        chunks.append(
            Chunk(
                chunk_id=results["ids"][0][len(chunks)],
                source_id=meta["source_id"],
                title=meta["title"],
                year=meta["year"],
                category=meta["category"],
                page_number=int(meta["page_number"]),
                text=doc,
                score=round(similarity, 4),
            )
        )
    return chunks
