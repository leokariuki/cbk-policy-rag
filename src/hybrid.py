"""Hybrid retrieval (dense + BM25 via RRF) with optional cross-encoder reranking.

Two-stage pipeline:
  Stage 1 — Candidate generation (this file, hybrid section):
    Dense retrieval gives top-N by semantic similarity.
    BM25 gives top-N by keyword match.
    Reciprocal Rank Fusion (RRF) merges both ranked lists into one.

  Stage 2 — Reranking (this file, rerank section):
    A cross-encoder reads (query, passage) pairs jointly — unlike bi-encoders
    that embed query and passage separately, a cross-encoder can attend to
    both at once, giving much more accurate relevance scores.
    We rerank the RRF candidates and return the top-k.

Why RRF instead of score interpolation?
  Dense scores are cosine similarities in [0,1]. BM25 scores are unbounded
  and corpus-dependent. Normalising them to the same scale is fragile.
  RRF uses only the *rank* of each document in each list, which is scale-free:
    RRF(d) = 1/(RRF_K + rank_dense(d)) + 1/(RRF_K + rank_bm25(d))
  RRF_K=60 is the standard smoothing constant from the original paper.

Why a cross-encoder reranker?
  The bi-encoder (MiniLM used in embed.py) embeds query and passage independently.
  That's fast enough to index thousands of documents but loses interaction signal.
  A cross-encoder sees "query [SEP] passage" as a single input — it can compare
  "February 2024" in the query against "February 6, 2024" in the passage directly.
  Cross-encoders are too slow to run over the full corpus, but fast enough to
  rerank 20-40 candidates.

Cross-encoder model: cross-encoder/ms-marco-MiniLM-L-6-v2
  ~22MB, runs on CPU, trained on MS MARCO passage ranking.
  Returns a relevance score (higher = more relevant); no calibrated threshold.
"""
from __future__ import annotations

from sentence_transformers import CrossEncoder
from sentence_transformers import SentenceTransformer

from config import EMBED_MODEL, RETRIEVE_K
from src.bm25_index import build_bm25, bm25_query
from src.retrieve import Chunk, get_collection

_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_RRF_K = 60
_CANDIDATE_N = 20   # candidates per retriever before merging

_bi_encoder: SentenceTransformer | None = None
_cross_encoder: CrossEncoder | None = None
_bm25_state: tuple | None = None


def _get_bi_encoder() -> SentenceTransformer:
    global _bi_encoder
    if _bi_encoder is None:
        _bi_encoder = SentenceTransformer(EMBED_MODEL)
    return _bi_encoder


def _get_cross_encoder() -> CrossEncoder:
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = CrossEncoder(_RERANKER_MODEL)
    return _cross_encoder


def _get_bm25():
    global _bm25_state
    if _bm25_state is None:
        _bm25_state = build_bm25()
    return _bm25_state


def _rrf_merge(
    dense_ids: list[str],
    bm25_ids: list[str],
) -> list[tuple[str, float]]:
    """Merge two ranked ID lists with Reciprocal Rank Fusion.

    Returns a list of (chunk_id, rrf_score) sorted descending.
    """
    scores: dict[str, float] = {}
    for rank, cid in enumerate(dense_ids, start=1):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (_RRF_K + rank)
    for rank, cid in enumerate(bm25_ids, start=1):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (_RRF_K + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def retrieve_hybrid(query: str, k: int = RETRIEVE_K) -> list[Chunk]:
    """Hybrid retrieval: dense + BM25 via RRF, then cross-encoder reranking.

    This is the improved retriever for M5. It replaces the naive retrieve()
    from src/retrieve.py in the eval harness, but retrieve() itself is
    untouched so baseline numbers remain reproducible.
    """
    # --- Stage 1a: Dense candidates ---
    model = _get_bi_encoder()
    collection = get_collection()
    q_emb = model.encode([query])[0].tolist()
    dense_results = collection.query(
        query_embeddings=[q_emb],
        n_results=_CANDIDATE_N,
        include=["documents", "metadatas", "distances"],
    )
    dense_ids = dense_results["ids"][0]

    # Build a lookup: chunk_id -> (text, metadata, dense_score)
    chunk_lookup: dict[str, dict] = {}
    for cid, doc, meta, dist in zip(
        dense_results["ids"][0],
        dense_results["documents"][0],
        dense_results["metadatas"][0],
        dense_results["distances"][0],
    ):
        chunk_lookup[cid] = {
            "text": doc,
            "meta": meta,
            "dense_score": round(1.0 - dist / 2.0, 4),
        }

    # --- Stage 1b: BM25 candidates ---
    bm25, corpus_chunks = _get_bm25()
    bm25_hits = bm25_query(query, bm25, corpus_chunks, top_n=_CANDIDATE_N)
    bm25_ids: list[str] = []
    for idx, score in bm25_hits:
        cid = corpus_chunks[idx]["chunk_id"]
        bm25_ids.append(cid)
        if cid not in chunk_lookup:
            chunk_lookup[cid] = {
                "text": corpus_chunks[idx]["text"],
                "meta": {
                    "source_id":   corpus_chunks[idx]["source_id"],
                    "title":       corpus_chunks[idx]["title"],
                    "year":        corpus_chunks[idx]["year"],
                    "category":    corpus_chunks[idx]["category"],
                    "page_number": corpus_chunks[idx]["page_number"],
                },
                "dense_score": 0.0,
            }

    # --- Stage 1c: RRF merge ---
    merged = _rrf_merge(dense_ids, bm25_ids)
    candidate_ids = [cid for cid, _ in merged[:_CANDIDATE_N * 2]]

    # --- Stage 2: Cross-encoder rerank ---
    cross_enc = _get_cross_encoder()
    pairs = [(query, chunk_lookup[cid]["text"]) for cid in candidate_ids]
    ce_scores = cross_enc.predict(pairs)

    reranked = sorted(
        zip(candidate_ids, ce_scores),
        key=lambda x: x[1],
        reverse=True,
    )

    # Build final Chunk list
    chunks: list[Chunk] = []
    for cid, ce_score in reranked[:k]:
        info = chunk_lookup[cid]
        meta = info["meta"]
        chunks.append(Chunk(
            chunk_id=cid,
            source_id=meta["source_id"],
            title=meta["title"],
            year=meta["year"],
            category=meta["category"],
            page_number=int(meta["page_number"]),
            text=info["text"],
            score=round(float(ce_score), 4),
        ))
    return chunks
