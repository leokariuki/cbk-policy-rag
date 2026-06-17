"""M4 entrypoint: run the full eval harness and print a results table.

This script produces the BASELINE numbers — the control group everything in M5
is measured against. The output is intentionally designed to be copy-pasteable
into a writeup as the "before" column.

Run:
    python scripts/run_milestone4.py
    python scripts/run_milestone4.py --k 10    # test recall@10
    python scripts/run_milestone4.py --save    # write results to eval/results_baseline.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from config import EVAL_SET, RETRIEVE_K
from src.evaluate import run_eval


def print_summary(summary, k: int, label: str = "baseline") -> None:
    print()
    print("=" * 65)
    print(f"  EVAL RESULTS — {label.upper()}  (k={k}, n={len(summary.results)})")
    print("=" * 65)
    print(f"  Recall@{k:<2}          : {summary.recall_at_k:.3f}")
    print(f"  MRR             : {summary.mrr:.3f}")
    print(f"  Avg Faithfulness: {summary.avg_faithfulness:.2f} / 5.0")
    print()

    # Per-category breakdown
    from collections import defaultdict
    by_cat: dict[str, list] = defaultdict(list)
    for r in summary.results:
        by_cat[r.retrieved_chunks[0].category if r.retrieved_chunks else "unknown"].append(r)

    # Break down by gold category instead (more meaningful)
    # We stored the category in the eval set — reload it
    df = pd.read_csv(EVAL_SET)
    cat_map = {r["question"]: r["category"] for _, r in df.iterrows()}
    by_cat2: dict[str, list] = defaultdict(list)
    for r in summary.results:
        cat = cat_map.get(r.question, "unknown")
        by_cat2[cat].append(r)

    print("  Per-category breakdown:")
    for cat, results in sorted(by_cat2.items()):
        r_at_k = sum(r.recall for r in results) / len(results)
        mrr = sum(r.reciprocal_rank for r in results) / len(results)
        faith = [r.faithfulness_score for r in results if r.faithfulness_score > 0]
        avg_f = sum(faith) / len(faith) if faith else 0
        print(f"    {cat:<20} n={len(results):>2}  recall={r_at_k:.2f}  mrr={mrr:.2f}  faith={avg_f:.1f}")

    # Misses — the most useful diagnostic
    misses = [r for r in summary.results if not r.recall]
    if misses:
        print(f"\n  MISSES ({len(misses)}) — gold page not in top-{k}:")
        for r in misses:
            print(f"    [{r.gold_source_id} p{r.gold_page}] {r.question[:60]}")

    # Low-faithfulness — hallucination signals
    low_faith = [r for r in summary.results if 0 < r.faithfulness_score <= 2]
    if low_faith:
        print(f"\n  LOW FAITHFULNESS (score ≤ 2):")
        for r in low_faith:
            print(f"    score={r.faithfulness_score}  {r.question[:60]}")
            print(f"      reason: {r.faithfulness_reason}")

    print("=" * 65)


def main() -> None:
    parser = argparse.ArgumentParser(description="M4: run eval harness")
    parser.add_argument("--k", type=int, default=RETRIEVE_K)
    parser.add_argument("--save", action="store_true", help="Save results to eval/")
    parser.add_argument("--label", type=str, default="baseline")
    args = parser.parse_args()

    df = pd.read_csv(EVAL_SET)
    eval_rows = df.to_dict(orient="records")

    print(f"Running eval on {len(eval_rows)} pairs (k={args.k}) ...\n")
    summary = run_eval(eval_rows, k=args.k)

    print_summary(summary, k=args.k, label=args.label)

    if args.save:
        out = ROOT / "eval" / f"results_{args.label}.json"
        payload = {
            "label": args.label,
            "k": args.k,
            "n": len(summary.results),
            "recall_at_k": round(summary.recall_at_k, 4),
            "mrr": round(summary.mrr, 4),
            "avg_faithfulness": round(summary.avg_faithfulness, 4),
            "per_query": [
                {
                    "question": r.question,
                    "hit_rank": r.hit_rank,
                    "recall": r.recall,
                    "reciprocal_rank": round(r.reciprocal_rank, 4),
                    "faithfulness_score": r.faithfulness_score,
                    "faithfulness_reason": r.faithfulness_reason,
                    "answer": r.answer,
                }
                for r in summary.results
            ],
        }
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        print(f"\n  Results saved to {out}")


if __name__ == "__main__":
    main()
