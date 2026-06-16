"""Download CBK PDFs listed in the manifest into data/raw/.

Why a manifest-driven download instead of just dropping files in a folder?
Reproducibility. Anyone can recreate the exact corpus from manifest.csv, and
the PDFs themselves stay gitignored (provenance/copyright). The manifest is the
committed source of truth; the bytes are not.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import requests

# A browser-like UA — some servers reject the default python-requests agent.
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; cbk-policy-rag/0.1)"}


@dataclass
class Document:
    """One row of the manifest, plus where its PDF lives on disk."""
    source_id: str
    title: str
    url: str
    year: str
    category: str
    path: Path


def read_manifest(manifest_path: Path, raw_dir: Path) -> list[Document]:
    """Parse manifest.csv into Document objects (no downloading yet)."""
    docs: list[Document] = []
    with manifest_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            # Skip blank/comment rows so the file can carry human notes.
            if not row.get("source_id") or row["source_id"].startswith("#"):
                continue
            docs.append(
                Document(
                    source_id=row["source_id"].strip(),
                    title=row["title"].strip(),
                    url=row["url"].strip(),
                    year=row["year"].strip(),
                    category=row["category"].strip(),
                    path=raw_dir / f"{row['source_id'].strip()}.pdf",
                )
            )
    return docs


def download(doc: Document, force: bool = False) -> bool:
    """Fetch one PDF to doc.path. Returns True if it downloaded, False if cached.

    Idempotent: skips files already on disk unless force=True, so re-running is
    cheap and offline-friendly.
    """
    if doc.path.exists() and not force:
        return False
    doc.path.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(doc.url, headers=_HEADERS, timeout=60, stream=True)
    resp.raise_for_status()
    with doc.path.open("wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
    return True


def download_all(docs: list[Document], force: bool = False) -> None:
    """Download every document, printing a per-file status line."""
    for doc in docs:
        action = "downloaded" if download(doc, force=force) else "cached"
        size_kb = doc.path.stat().st_size // 1024
        print(f"  [{action:>10}] {doc.source_id:<12} {size_kb:>6} KB  {doc.title}")
