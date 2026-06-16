"""Extract and clean text from CBK PDFs, one page at a time.

Why clean at all? PDFs encode layout, not meaning. Raw extraction gives you:
  - Words split mid-syllable across lines ("infla-\ntion")
  - Headers/footers stamped on every page ("Central Bank of Kenya  |  2024")
  - Page numbers and section decorators floating in the text stream

These artifacts corrupt chunks and pollute embeddings — garbage in, garbage out.
We fix two structural problems here (de-hyphenation, boilerplate removal) and
keep everything else minimal so the text stays as close to the original as
possible. Over-cleaning is as dangerous as under-cleaning.
"""
from __future__ import annotations

import re
from pathlib import Path

import pdfplumber


def _dehyphenate(text: str) -> str:
    """Join words split across lines with a hyphen.

    PDFs typeset "infla-\ntion" as two tokens. After joining they become
    "inflation", which the tokeniser and embedder handle correctly.
    We only join hyphen+newline when the character before is a letter and
    after is a lowercase letter — protecting real hyphenated compounds.
    """
    return re.sub(r"([a-zA-Z])-\n([a-z])", r"\1\2", text)


def _strip_boilerplate(lines: list[str]) -> list[str]:
    """Remove running headers, footers, and standalone page numbers.

    CBK reports repeat the institution name, report title, and page counter on
    almost every page. These repeat nearly verbatim, so they become very high-
    frequency n-grams that hurt retrieval: every chunk "matches" a query that
    happens to share a word with the header.

    Heuristic: drop a line if it:
      - is very short (≤ 5 words) AND
      - consists mostly of digits, title-cased words, or known boilerplate phrases.

    This is a heuristic, not a parser. It will occasionally drop a legitimate
    short line, but that is a better trade-off than index pollution.
    """
    boilerplate_patterns = [
        re.compile(r"^\s*\d+\s*$"),                        # bare page number
        re.compile(r"central\s+bank\s+of\s+kenya", re.I),  # institution name
        re.compile(r"^\s*www\.\S+\s*$"),                    # URL-only lines
    ]
    cleaned: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            cleaned.append("")
            continue
        word_count = len(stripped.split())
        if word_count <= 5 and any(p.search(stripped) for p in boilerplate_patterns):
            continue
        cleaned.append(stripped)
    return cleaned


def extract_pages(pdf_path: Path) -> list[dict]:
    """Extract cleaned text from each page of a PDF.

    Returns a list of dicts:
        {"page_number": int, "text": str}

    Page numbers are 1-indexed (matching what you'd cite in a reference).
    Pages with no extractable text (scanned images, blank pages) are skipped.
    """
    pages: list[dict] = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            raw = page.extract_text() or ""
            if not raw.strip():
                continue                       # skip unextractable / blank pages

            text = _dehyphenate(raw)
            lines = _strip_boilerplate(text.splitlines())
            text = "\n".join(lines).strip()

            if text:
                pages.append({"page_number": i, "text": text})
    return pages
