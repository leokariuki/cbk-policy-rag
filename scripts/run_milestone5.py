"""M5 entrypoint: hybrid retrieval + reranker eval, compared to baseline.

Every improvement is justified by a metric move against the M4 baseline.
The baseline JSON (eval/results_baseline.json) is the control group.

Run:
    python scripts/run_milestone5.py
    python scripts/run_milestone5.py --save    # write results_hybrid.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from config import EVAL_SET, RETRIEVE_K
from src.evaluate import EvalResult, EvalSummary, judge_faithfulness
from src.hybrid import retrieve_hybrid


def run_eval_hybrid(eval_rows: list[dict], k: int = RETRIEVE_K) -> EvalSummary:
    """Same eval loop as M4 but using retrieve_hybrid() instead of retrieve()."""
    from src.evaluate import _find_hit_rank
    from src.generate import generate

    summary = EvalSummary()
    for i, row in enumerate(eval_rows, start=1):
        query = row["question"]
        gold_source = row["source_id"]
        gold_page = int(row["page_number"])

        chunks = retrieve_hybrid(query, k=k)
        hit_rank = _find_hit_rank(chunks, gold_source, gold_page)
        answer = generate(query, chunks)
        score, reason = judge_faithfulness(query, answer, chunks)

        result = EvalResult(
            question=query,
            gold_source_id=gold_source,
            gold_page=gold_page,
            retrieved_chunks=chunks,
            answer=answer,
            hit_rank=hit_rank,
            faithfulness_score=score,
            faithfulness_reason=reason,
        )
        summary.results.append(result)

        hit_str = f"rank {hit_rank}" if hit_rank else "MISS"
        print(
            f"  [{i:>2}/{len(eval_rows)}] "
            f"{'HIT':>4} ({hit_str:<6}) "
            f"RR={result.reciprocal_rank:.2f}  "
            f"faith={score}/5  "
            f"{query[:55]}"
        )
    return summary


def load_baseline() -> dict | None:
    path = ROOT / "eval" / "results_baseline.json"
    if path.exists():
        return json.loads(path.read_text())
    return None


def print_comparison(summary: EvalSummary, k: int, baseline: dict | None) -> None:
    print()
    print("=" * 65)
    print(f"  M5 RESULTS — HYBRID + RERANKER  (k={k}, n={len(summary.results)})")
    print("=" * 65)

    r_at_k = summary.recall_at_k
    mrr    = summary.mrr
    faith  = summary.avg_faithfulness

    if baseline:
        b_r = baseline["recall_at_k"]
        b_m = baseline["mrr"]
        b_f = baseline["avg_faithfulness"]

        def delta(new, old):
            d = new - old
            sign = "+" if d >= 0 else ""
            return f"{sign}{d:+.3f}"

        print(f"  {'Metric':<22} {'Baseline':>10} {'Hybrid+RR':>10} {'Delta':>8}")
        print(f"  {'-'*22} {'-'*10} {'-'*10} {'-'*8}")
        print(f"  {'Recall@'+str(k):<22} {b_r:>10.3f} {r_at_k:>10.3f} {delta(r_at_k, b_r):>8}")
        print(f"  {'MRR':<22} {b_m:>10.3f} {mrr:>10.3f} {delta(mrr, b_m):>8}")
        print(f"  {'Avg Faithfulness':<22} {b_f:>10.2f} {faith:>10.2f} {delta(faith, b_f):>8}")
    else:
        print(f"  Recall@{k}: {r_at_k:.3f}")
        print(f"  MRR      : {mrr:.3f}")
        print(f"  Faith    : {faith:.2f}/5")

    # Per-category
    df = pd.read_csv(EVAL_SET)
    cat_map = {r["question"]: r["category"] for _, r in df.iterrows()}
    by_cat: dict[str, list] = defaultdict(list)
    for r in summary.results:
        by_cat[cat_map.get(r.question, "unknown")].append(r)

    print("\n  Per-category (hybrid+reranker):")
    for cat, results in sorted(by_cat.items()):
        rc = sum(r.recall for r in results) / len(results)
        mm = sum(r.reciprocal_rank for r in results) / len(results)
        fs = [r.faithfulness_score for r in results if r.faithfulness_score > 0]
        af = sum(fs) / len(fs) if fs else 0
        print(f"    {cat:<20} n={len(results):>2}  recall={rc:.2f}  mrr={mm:.2f}  faith={af:.1f}")

    misses = [r for r in summary.results if not r.recall]
    if misses:
        print(f"\n  Remaining misses ({len(misses)}):")
        for r in misses:
            print(f"    [{r.gold_source_id} p{r.gold_page}] {r.question[:60]}")
    else:
        print("\n  No misses — perfect recall@k!")

    print("=" * 65)


def main() -> None:
    parser = argparse.ArgumentParser(description="M5: hybrid retrieval + reranker eval")
    parser.add_argument("--k", type=int, default=RETRIEVE_K)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(EVAL_SET)
    eval_rows = df.to_dict(orient="records")
    baseline = load_baseline()

    print("Loading BM25 index and cross-encoder (first run downloads ~22MB model) ...")
    print(f"Running eval on {len(eval_rows)} pairs (k={args.k}) ...\n")

    summary = run_eval_hybrid(eval_rows, k=args.k)
    print_comparison(summary, k=args.k, baseline=baseline)

    if args.save:
        out = ROOT / "eval" / "results_hybrid.json"
        payload = {
            "label": "hybrid",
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
