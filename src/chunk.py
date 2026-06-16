"""Split cleaned page text into overlapping word-count chunks.

Why chunk at all?
  Embedding models have a token limit (~512 tokens). A 100-page PDF can't be
  embedded whole. More importantly, a retrieval query should match a *specific
  paragraph*, not an entire report.

Why overlap?
  Answers often straddle chunk boundaries. With zero overlap, a sentence split
  across two chunks may be retrieved neither. Overlap of ~40 words ensures
  every sentence appears fully in at least one chunk.

Why word-count instead of character-count or token-count?
  Word count is the most readable unit for tuning. 220 words ≈ 1 dense
  paragraph ≈ ~300 tokens for most English-like text — safely under the
  sentence-transformers limit and large enough to carry context.

The key invariant: every chunk carries source_id + title + page_number.
This metadata must survive every stage of the pipeline. It is what lets the
system say "See: Bank Supervision Annual Report 2024, page 47."
"""
from __future__ import annotations

import json
from pathlib import Path

from config import CHUNK_WORDS, CHUNK_OVERLAP_WORDS


def _chunk_words(text: str, size: int, overlap: int) -> list[str]:
    """Split text into overlapping windows of `size` words."""
    words = text.split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = start + size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += size - overlap
    return chunks


def chunk_document(
    pages: list[dict],
    source_id: str,
    title: str,
    year: str,
    category: str,
    chunk_size: int = CHUNK_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> list[dict]:
    """Turn a list of cleaned pages into a list of chunks.

    Each chunk is a dict ready for JSON serialisation:
        {
            "chunk_id":    "mpc_2024_02_p3_c1",
            "source_id":   "mpc_2024_02",
            "title":       "MPC Press Release - Meeting of February 6, 2024",
            "year":        "2024",
            "category":    "monetary_policy",
            "page_number": 3,
            "text":        "...",
        }
    """
    chunks: list[dict] = []
    for page in pages:
        page_num = page["page_number"]
        page_text = page["text"]
        for i, text in enumerate(_chunk_words(page_text, chunk_size, overlap), start=1):
            if text.strip():
                chunks.append({
                    "chunk_id":   f"{source_id}_p{page_num}_c{i}",
                    "source_id":  source_id,
                    "title":      title,
                    "year":       year,
                    "category":   category,
                    "page_number": page_num,
                    "text":        text,
                })
    return chunks


def write_corpus(chunks: list[dict], corpus_path: Path) -> None:
    """Write chunks to a JSONL file (one JSON object per line).

    JSONL is the right format here: it's streamable, appendable, and
    readable line-by-line without loading the whole file into memory.
    """
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    with corpus_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
