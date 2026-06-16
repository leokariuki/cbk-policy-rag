"""M1 entrypoint: download -> clean -> chunk -> corpus.jsonl

Run:
    python scripts/run_milestone1.py               # download + process
    python scripts/run_milestone1.py --no-download # reprocess cached PDFs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to path so `import config` and `from src.*` work without
# installing the package.
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from config import CHUNK_OVERLAP_WORDS, CHUNK_WORDS, CORPUS, MANIFEST, PROCESSED_DIR, RAW_DIR
from src.chunk import chunk_document, write_corpus
from src.clean import extract_pages
from src.ingest import download_all, read_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="M1: ingest -> clean -> chunk")
    parser.add_argument("--no-download", action="store_true", help="Skip downloading PDFs")
    args = parser.parse_args()

    print("=" * 60)
    print("M1: ingest -> clean -> chunk")
    print(f"  manifest : {MANIFEST}")
    print(f"  raw dir  : {RAW_DIR}")
    print(f"  corpus   : {CORPUS}")
    print(f"  chunk    : {CHUNK_WORDS} words, {CHUNK_OVERLAP_WORDS} overlap")
    print("=" * 60)

    # 1. Read manifest
    docs = read_manifest(MANIFEST, RAW_DIR)
    print(f"\n[1/3] Manifest: {len(docs)} documents\n")

    # 2. Download
    if not args.no_download:
        print("[2/3] Downloading PDFs ...\n")
        download_all(docs)
    else:
        print("[2/3] Skipping download (--no-download)\n")

    # 3. Clean + chunk -> corpus.jsonl
    print("\n[3/3] Cleaning and chunking ...\n")
    all_chunks: list[dict] = []
    for doc in docs:
        if not doc.path.exists():
            print(f"  MISSING: {doc.path} — skipping (run without --no-download)")
            continue
        pages = extract_pages(doc.path)
        chunks = chunk_document(
            pages,
            source_id=doc.source_id,
            title=doc.title,
            year=doc.year,
            category=doc.category,
        )
        all_chunks.extend(chunks)
        print(f"  {doc.source_id:<14} {len(pages):>3} pages -> {len(chunks):>4} chunks")

    write_corpus(all_chunks, CORPUS)

    # Summary
    print("\n" + "=" * 60)
    print("DONE")
    print(f"  total chunks : {len(all_chunks)}")
    print(f"  corpus file  : {CORPUS}")
    print(f"  size         : {CORPUS.stat().st_size // 1024} KB")

    # Sanity check: print the first chunk so you can eyeball the output
    if all_chunks:
        print("\nFirst chunk (sanity check):")
        c = all_chunks[0]
        print(f"  chunk_id   : {c['chunk_id']}")
        print(f"  source     : {c['title']} p.{c['page_number']}")
        print(f"  text[:200] : {c['text'][:200]!r}")
    print("=" * 60)


if __name__ == "__main__":
    main()
