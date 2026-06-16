"""M2 entrypoint: build the vector index, then run demo queries.

Run:
    python scripts/run_milestone2.py           # build index + demo queries
    python scripts/run_milestone2.py --force   # rebuild index from scratch
    python scripts/run_milestone2.py --query "your question here"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from config import RETRIEVE_K
from src.embed import build_index
from src.retrieve import retrieve

# A set of demo queries that span both document categories.
# Deliberately phrased differently from how the documents phrase the answers —
# this tests whether semantic search actually generalises, not just keyword match.
DEMO_QUERIES = [
    "What was the Central Bank Rate decision in February 2024?",
    "How many commercial banks were operating in Kenya in 2023?",
    "What is Kenya's current account deficit as a percentage of GDP?",
    "What actions did CBK take regarding anti-money laundering?",
    "What is the inflation outlook for 2025?",
]


def print_results(query: str, chunks: list) -> None:
    print(f"\n  Query: {query!r}")
    print(f"  {'SCORE':<7} {'SOURCE':<15} {'PG':<4}  SNIPPET")
    print(f"  {'-'*7} {'-'*15} {'-'*4}  {'-'*45}")
    for c in chunks:
        snippet = c.text[:80].replace("\n", " ")
        print(f"  {c.score:.4f}  {c.source_id:<15} p{c.page_number:<3}  {snippet}...")


def main() -> None:
    parser = argparse.ArgumentParser(description="M2: build index + demo retrieval")
    parser.add_argument("--force", action="store_true", help="Rebuild index from scratch")
    parser.add_argument("--query", type=str, help="Run a single custom query")
    args = parser.parse_args()

    print("=" * 60)
    print("M2: embeddings + Chroma + dense retrieval")
    print("=" * 60)

    print("\n[1/2] Building vector index ...")
    build_index(force=args.force)

    print(f"\n[2/2] Demo queries (k={RETRIEVE_K}) ...")
    queries = [args.query] if args.query else DEMO_QUERIES
    for q in queries:
        chunks = retrieve(q)
        print_results(q, chunks)

    print("\n" + "=" * 60)
    print("M2 complete. retrieve(query, k) is ready for M3/M4.")
    print("=" * 60)


if __name__ == "__main__":
    main()
