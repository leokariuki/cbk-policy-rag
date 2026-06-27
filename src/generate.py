"""Generate a cited answer from retrieved chunks using Groq (free tier).

The core prompt discipline: cite-only generation. The model is instructed to
answer *only* from the provided passages and say "not found in the provided
sources" when they don't contain the answer. This is a first-class requirement,
not a nicety — it's what makes faithfulness measurable and the system trustworthy.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from config import GROQ_CALL_DELAY, GROQ_MODEL
from src.retrieve import Chunk

# Load .env from project root regardless of where Streamlit's CWD is
_ENV_PATH = Path(__file__).parent.parent / ".env"
load_dotenv(_ENV_PATH)

_client: Groq | None = None


def _get_key() -> str:
    """Read key from .env (local) or Streamlit secrets (cloud deployment)."""
    key = os.getenv("GROQ_API_KEY")
    if not key:
        try:
            import streamlit as st
            key = st.secrets.get("GROQ_API_KEY", "")
        except Exception:
            pass
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY not set. Add it to .env (local) or Streamlit secrets (cloud)."
        )
    return key


def _get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=_get_key())
    return _client


def _format_passages(chunks: list[Chunk]) -> str:
    """Format retrieved chunks as numbered passages for the prompt."""
    parts = []
    for i, c in enumerate(chunks, start=1):
        parts.append(
            f"[{i}] {c.citation()}\n{c.text}"
        )
    return "\n\n".join(parts)


_SYSTEM_PROMPT = """You are a research assistant specialising in Kenyan monetary \
policy and banking supervision. Answer questions using ONLY the passages provided. \
Cite each passage you draw on as [1], [2], etc. at the end of the relevant sentence. \
If the answer cannot be found in the provided passages, say exactly: \
"Not found in the provided sources." Do not use any outside knowledge."""


def generate(query: str, chunks: list[Chunk]) -> str:
    """Generate a cited answer from retrieved chunks.

    Returns the raw answer string. Callers (eval harness, UI) decide how to
    display it.
    """
    passages = _format_passages(chunks)
    user_message = f"Passages:\n\n{passages}\n\nQuestion: {query}"

    time.sleep(GROQ_CALL_DELAY)
    response = _get_client().chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.0,   # deterministic — eval results must be reproducible
        max_tokens=512,
    )
    return response.choices[0].message.content.strip()
