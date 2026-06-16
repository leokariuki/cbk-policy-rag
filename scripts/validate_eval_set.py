"""Validate every eval pair: confirm the answer text appears in the cited page.

This script is the quality gate for M3. An eval pair is only trustworthy if
the answer can be found in the cited source+page. If it can't, it means we
mis-remembered the page number or the answer was paraphrased — both are bugs
in the eval set, not in the system.

Run:
    python scripts/validate_eval_set.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from config import CORPUS, EVAL_SET


def load_corpus_index(corpus_path: Path) -> dict[tuple[str, int], list[str]]:
    """Build a lookup: (source_id, page_number) -> [chunk texts]."""
    index: dict[tuple[str, int], list[str]] = {}
    with corpus_path.open(encoding="utf-8") as f:
        for line in f:
            chunk = json.loads(line)
            key = (chunk["source_id"], chunk["page_number"])
            index.setdefault(key, []).append(chunk["text"].lower())
    return index


def main() -> None:
    df = pd.read_csv(EVAL_SET)
    index = load_corpus_index(CORPUS)

    passed = 0
    failed = 0
    print(f"Validating {len(df)} eval pairs against corpus ...\n")

    for _, row in df.iterrows():
        key = (row["source_id"], int(row["page_number"]))
        page_chunks = index.get(key, [])
        page_text = " ".join(page_chunks)

        # Check whether a meaningful fragment of the answer appears on the page.
        # We use the first 40 chars of the answer (enough to be distinctive,
        # short enough to survive minor whitespace differences from PDF extraction).
        answer_fragment = row["answer"][:40].lower().strip()
        found = answer_fragment in page_text

        status = "PASS" if found else "FAIL"
        if found:
            passed += 1
        else:
            failed += 1
            print(f"  [{status}] {row['source_id']} p{row['page_number']}")
            print(f"         Q: {row['question'][:70]}")
            print(f"         A: {row['answer'][:70]}")
            print(f"         Looking for: {answer_fragment!r}")
            print()

    print("=" * 55)
    print(f"  PASSED: {passed}/{len(df)}")
    if failed:
        print(f"  FAILED: {failed}/{len(df)}")
        print("\n  Fix the FAILED pairs: check the correct page number")
        print("  in data/raw/<source_id>.pdf and update eval_set.csv.")
        sys.exit(1)
    else:
        print("  All pairs validated. eval_set.csv is trustworthy.")
    print("=" * 55)


if __name__ == "__main__":
    main()
