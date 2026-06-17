"""Build and query a BM25 keyword index over the corpus.

Why BM25 alongside dense retrieval?
Dense embeddings capture *meaning* — "CBR" ≈ "central bank rate" ≈ "interest rate".
That's powerful, but it means "February 2024" and "December 2025" look nearly
identical in vector space. BM25 is the opposite: it scores exact token matches,
so "February 2024" strongly outscores "December 2025" for a query about February.

The two retrievers are complementary. Dense wins on paraphrase and concept
generalization. BM25 wins on dates, proper nouns, specific figures, and acronyms.
Combining them (see hybrid.py) covers both failure modes.

BM25Okapi: the standard variant that normalises for document length, preventing
long BSD annual reports from dominating just because they contain more words.
"""
from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from config import CORPUS

_BM25_CACHE = CORPUS.parent / "bm25_index.pkl"


def _tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumeric, keep tokens ≥ 2 chars.

    Keeping numbers intact ("2024", "13.00") is critical — they are exactly
    what BM25 is best at matching.
    """
    return [t for t in re.split(r"[^a-z0-9.]+", text.lower()) if len(t) >= 2]


def build_bm25(force: bool = False) -> tuple[BM25Okapi, list[dict]]:
    """Build (or load cached) BM25 index over corpus.jsonl.

    Returns (bm25, chunks) — we need the chunk list to map BM25 ranks back to
    chunk metadata, since BM25 returns scores by position in the corpus array.
    """
    if _BM25_CACHE.exists() and not force:
        with _BM25_CACHE.open("rb") as f:
            return pickle.load(f)

    chunks = [json.loads(l) for l in CORPUS.open(encoding="utf-8") if l.strip()]
    tokenized = [_tokenize(c["text"]) for c in chunks]
    bm25 = BM25Okapi(tokenized)

    with _BM25_CACHE.open("wb") as f:
        pickle.dump((bm25, chunks), f)
    print(f"  BM25 index built: {len(chunks)} documents -> {_BM25_CACHE.name}")
    return bm25, chunks


def bm25_query(query: str, bm25: BM25Okapi, chunks: list[dict], top_n: int = 20) -> list[tuple[int, float]]:
    """Return (corpus_index, score) pairs for the top_n BM25 hits.

    top_n is larger than the final k we return to the user — the reranker
    (or RRF merge) will cut it down to k. Casting a wider net at this stage
    is cheap and improves recall.
    """
    tokens = _tokenize(query)
    scores = bm25.get_scores(tokens)
    # argsort descending
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    return ranked[:top_n]
