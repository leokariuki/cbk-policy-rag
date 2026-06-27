"""Eval harness: retrieval metrics (recall@k, MRR) + faithfulness (LLM-as-judge).

Why these three metrics?

  recall@k   — Did we retrieve the right chunk at all?
               This is the ceiling on answer quality. If the right page is never
               retrieved, no amount of generation cleverness will save us.

  MRR        — How high up is the first correct chunk?
               Recall@k treats rank 1 and rank 5 identically; MRR rewards
               putting the answer at the top, which matters if we later use
               only the top-1 or top-2 chunks to generate.

  faithfulness — Does the generated answer stay within the retrieved text?
               Scored 1-5 by an LLM judge (Groq). This detects hallucination:
               cases where the model "knows" the answer from training data but
               the retrieved chunks don't support it. A faithful answer at
               score 1 is a red flag even if retrieval was perfect.

Together they let you tell the full story: "Retrieval recall improved; generation
faithfulness held steady; no regressions."
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from config import GROQ_CALL_DELAY, JUDGE_MODEL, RETRIEVE_K
from src.generate import generate
from src.retrieve import Chunk, retrieve

load_dotenv(Path(__file__).parent.parent / ".env")

_judge_client: Groq | None = None


def _get_judge() -> Groq:
    global _judge_client
    if _judge_client is None:
        key = os.getenv("GROQ_API_KEY", "")
        if not key:
            try:
                import streamlit as st
                key = st.secrets.get("GROQ_API_KEY", "")
            except Exception:
                pass
        if not key:
            raise RuntimeError("GROQ_API_KEY not set.")
        _judge_client = Groq(api_key=key)
    return _judge_client


_JUDGE_SYSTEM = """You are an evaluation judge assessing whether an AI answer is \
faithful to a set of source passages. Faithful means: every claim in the answer \
is directly supported by (or is a paraphrase of) the provided passages. No outside \
knowledge is allowed.

Score the answer on this scale:
  5 — Fully faithful: every claim is supported; no unsupported additions.
  4 — Mostly faithful: one minor unsupported detail, but core answer is grounded.
  3 — Partially faithful: some claims supported, but notable unsupported content.
  2 — Mostly unfaithful: core answer relies on outside knowledge.
  1 — Not faithful: answer ignores or contradicts the passages.

Respond with ONLY a JSON object: {"score": <int>, "reason": "<one sentence>"}"""


def judge_faithfulness(query: str, answer: str, chunks: list[Chunk]) -> tuple[int, str]:
    """Ask the LLM judge to score answer faithfulness on 1-5.

    Returns (score, reason). On parse failure returns (0, error message) so
    the harness can continue without crashing.
    """
    passages = "\n\n".join(f"[{i+1}] {c.text}" for i, c in enumerate(chunks))
    user_msg = (
        f"Question: {query}\n\n"
        f"Passages:\n{passages}\n\n"
        f"Answer to judge:\n{answer}"
    )
    try:
        time.sleep(GROQ_CALL_DELAY)
        resp = _get_judge().chat.completions.create(
            model=JUDGE_MODEL,
            messages=[
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=128,
            response_format={"type": "json_object"},
        )
        import json
        parsed = json.loads(resp.choices[0].message.content)
        return int(parsed["score"]), parsed.get("reason", "")
    except Exception as e:
        return 0, f"judge error: {e}"


@dataclass
class EvalResult:
    """Per-query evaluation result."""
    question: str
    gold_source_id: str
    gold_page: int
    retrieved_chunks: list[Chunk]
    answer: str
    hit_rank: int | None      # 1-indexed rank of first correct chunk; None if miss
    faithfulness_score: int   # 1-5; 0 on error
    faithfulness_reason: str

    @property
    def recall(self) -> int:
        """1 if gold page retrieved at any rank, else 0."""
        return 1 if self.hit_rank is not None else 0

    @property
    def reciprocal_rank(self) -> float:
        """1/rank of first correct chunk, or 0.0 if miss."""
        return 1.0 / self.hit_rank if self.hit_rank else 0.0


@dataclass
class EvalSummary:
    results: list[EvalResult] = field(default_factory=list)

    @property
    def recall_at_k(self) -> float:
        return sum(r.recall for r in self.results) / len(self.results)

    @property
    def mrr(self) -> float:
        return sum(r.reciprocal_rank for r in self.results) / len(self.results)

    @property
    def avg_faithfulness(self) -> float:
        scored = [r.faithfulness_score for r in self.results if r.faithfulness_score > 0]
        return sum(scored) / len(scored) if scored else 0.0


def _find_hit_rank(chunks: list[Chunk], gold_source_id: str, gold_page: int) -> int | None:
    """Return 1-indexed rank of first chunk matching gold (source_id, page), or None."""
    for i, c in enumerate(chunks, start=1):
        if c.source_id == gold_source_id and c.page_number == gold_page:
            return i
    return None


def run_eval(
    eval_rows: list[dict],
    k: int = RETRIEVE_K,
    verbose: bool = True,
) -> EvalSummary:
    """Run the full eval loop over a list of eval set rows.

    Each row must have: question, answer (gold), source_id, page_number.
    """
    summary = EvalSummary()

    for i, row in enumerate(eval_rows, start=1):
        query = row["question"]
        gold_source = row["source_id"]
        gold_page = int(row["page_number"])

        # Retrieve
        chunks = retrieve(query, k=k)
        hit_rank = _find_hit_rank(chunks, gold_source, gold_page)

        # Generate
        answer = generate(query, chunks)

        # Judge faithfulness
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

        if verbose:
            hit_str = f"rank {hit_rank}" if hit_rank else "MISS"
            print(
                f"  [{i:>2}/{len(eval_rows)}] "
                f"recall={'HIT':>4} ({hit_str:<6}) "
                f"RR={result.reciprocal_rank:.2f}  "
                f"faith={score}/5  "
                f"{query[:55]}"
            )

    return summary
