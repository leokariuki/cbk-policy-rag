"""CBK Policy RAG — Streamlit UI (M6).

Two tabs:
  Ask           — question → hybrid retrieval → cited answer
  How it works  — engineering writeup with before/after metrics
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CBK Policy RAG",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🏦 CBK Policy RAG")
    st.caption("Retrieval-Augmented Generation over Central Bank of Kenya reports")

    st.markdown("---")
    st.markdown("**Corpus**")
    st.markdown(
        "- 3 × MPC Press Releases (2024–2025)\n"
        "- 1 × Monetary Policy Statement (June 2025)\n"
        "- 2 × Bank Supervision Annual Reports (2023–2024)\n"
        "- **780 chunks** from 6 documents"
    )

    st.markdown("---")
    st.markdown("**Retrieval**")
    st.markdown(
        "Dense (MiniLM-L6) + BM25 → RRF merge → "
        "Cross-encoder reranker (ms-marco-MiniLM-L-6)"
    )

    st.markdown("---")
    st.markdown("**Eval results (n=30)**")
    col1, col2 = st.columns(2)
    col1.metric("Recall@5", "0.767", "+0.267 vs naive")
    col2.metric("MRR", "0.646", "+0.344 vs naive")
    st.metric("Avg Faithfulness", "4.07 / 5.0", "+0.52 vs naive")

    st.markdown("---")
    st.caption("Source PDFs © Central Bank of Kenya. Not committed to git.")

# ── Example questions ─────────────────────────────────────────────────────────
EXAMPLES = [
    "What CBR decision was made at the December 2025 MPC meeting?",
    "What was Kenya's overall inflation in November 2025?",
    "How many commercial banks were operating in Kenya as at December 31, 2023?",
    "What compliance framework deficiency caused Kenya to be placed on the FATF grey list?",
    "What was the average commercial bank lending rate in March 2025?",
    "What were CBK's foreign exchange reserves at the December 2025 MPC meeting?",
    "By how much did customer deposits in Kenya's banking sector grow in 2023?",
    "What was private sector credit growth in June 2025?",
]

# ── Cached resource loading ───────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading retrieval models (one-time, ~10s) …")
def load_retriever():
    from src.hybrid import retrieve_hybrid
    return retrieve_hybrid


@st.cache_resource(show_spinner=False)
def load_generator():
    from src.generate import generate
    return generate


# ── Tab layout ────────────────────────────────────────────────────────────────
tab_ask, tab_how = st.tabs(["💬 Ask", "⚙️ How it works"])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — ASK
# ═══════════════════════════════════════════════════════════════════════════════
with tab_ask:
    st.header("Ask a question about CBK policy")
    st.caption(
        "Answers are grounded in retrieved passages only. "
        "Every claim cites the source document and page number."
    )

    # Example question buttons
    st.markdown("**Try an example:**")
    cols = st.columns(4)
    clicked = None
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 4].button(ex[:55] + ("…" if len(ex) > 55 else ""), key=f"ex_{i}"):
            clicked = ex

    st.markdown("")
    query = st.text_input(
        "Or type your own question:",
        value=clicked or "",
        placeholder="e.g. What was the CBR decision in February 2024?",
    )

    if query:
        retrieve_hybrid = load_retriever()
        generate = load_generator()

        with st.spinner("Retrieving and generating …"):
            try:
                chunks = retrieve_hybrid(query, k=5)
                answer = generate(query, chunks)
            except Exception as e:
                st.error(f"Error: {e}")
                st.stop()

        # ── Answer ────────────────────────────────────────────────────────────
        st.markdown("---")
        st.subheader("Answer")
        st.markdown(answer)

        # ── Retrieved passages ────────────────────────────────────────────────
        st.markdown("---")
        st.subheader(f"Retrieved passages (top {len(chunks)})")
        for i, c in enumerate(chunks, start=1):
            score_pct = f"{c.score:.2f}" if c.score < 10 else f"{c.score:.0f}"
            with st.expander(f"[{i}] {c.citation()}  —  score {score_pct}"):
                st.markdown(f"**Source:** {c.title}")
                st.markdown(f"**Page:** {c.page_number}  |  **Category:** {c.category}  |  **Year:** {c.year}")
                st.markdown("---")
                st.markdown(c.text)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — HOW IT WORKS (engineering writeup)
# ═══════════════════════════════════════════════════════════════════════════════
with tab_how:
    st.header("Engineering writeup")
    st.caption("The headline of this project is evaluation, not the chatbot.")

    st.markdown("""
## What this is

A retrieval-augmented generation (RAG) system that answers questions about Kenyan
monetary policy and banking supervision, grounded entirely in the Central Bank of
Kenya's own published reports. Every answer cites the exact source document and page.

The real deliverable is the **before/after evaluation story**: a baseline was
measured, a specific change was made, and the metric moved. That's what distinguishes
an engineering project from a demo.

---

## Pipeline

```
PDFs (CBK) → extract+clean → chunk → embed → Chroma
                                                ↓
question → embed ──────────────────────→ dense retrieve ──┐
        → tokenize ──────────────────→ BM25 retrieve   ──┤→ RRF merge → reranker → top-5
                                                           │
                                          ┌────────────────┘
                                          ↓
                                  cite-only prompt → Groq LLM → cited answer
                                          ↓
                              eval harness ← fixed Q/A set (n=30)
                                  recall@k, MRR, faithfulness
```

---

## Milestones

### M1 — Ingest → clean → chunk

Six real CBK PDFs downloaded from the manifest. Two cleaning steps that matter:

**De-hyphenation** — PDFs store typesetting, not words. "infla-\\ntion" across a
line break becomes "inflation" after a four-line regex. Without it, the embedder
sees two meaningless tokens.

**Boilerplate stripping** — "Central Bank of Kenya" appears on every page header.
Left in, it becomes a high-frequency n-gram that makes every chunk match any
query containing "Kenya."

Output: `corpus.jsonl` — 780 chunks, each carrying `source_id`, `title`,
`page_number`, `category`. This metadata contract is the invariant that every
downstream stage depends on.

### M2 — Embeddings + dense retrieval (the naive baseline)

`all-MiniLM-L6-v2` (22MB, runs locally, zero cost) embeds every chunk into a
384-dimensional vector. Chroma stores them with cosine distance. `retrieve(query, k)`
embeds the query and returns the k nearest chunks.

Why this model? Fast on CPU, trained on semantic similarity, fits the free-cost
constraint. The important thing at this stage is not quality — it's having a
**working, measured baseline** to improve against.

### M3 — Eval set

30 Q/A pairs, each grounded in a specific `(source_id, page_number)`. Every answer
is a verbatim figure or short phrase from the cited page. A validation script
confirmed all 30 appear in the corpus — no paraphrasing, no hallucinated facts.

Design choices:
- **8 date/number pairs** deliberately included (e.g. "fuel inflation in January 2024",
  "CBR at December 2025 MPC") — these are the known weakness of dense retrieval.
- **6 bank supervision pairs** from 130–170-page documents — the hard case for
  finding a specific page in a long document.

The eval set is treated as load-bearing. Changing it invalidates prior numbers.

### M4 — Baseline measurement

""")

    # Load baseline JSON for live numbers
    baseline_path = ROOT / "eval" / "results_baseline.json"
    hybrid_path   = ROOT / "eval" / "results_hybrid.json"

    if baseline_path.exists():
        b = json.loads(baseline_path.read_text())
        st.markdown(f"""
| Metric | Baseline (dense only) |
|--------|----------------------|
| Recall@5 | **{b['recall_at_k']:.3f}** |
| MRR | **{b['mrr']:.3f}** |
| Avg Faithfulness | **{b['avg_faithfulness']:.2f} / 5.0** |
""")

    st.markdown("""
Key finding from the baseline: **bank_supervision recall = 0.17**. Dense retrieval
was nearly useless on 130–170 page documents — the specific page got lost among
hundreds of semantically similar pages. And 8 of the date/number questions were
misses because "February 2024" and "December 2025" look nearly identical to an
embedding model.

### M5 — Hybrid retrieval + cross-encoder reranker

Two independent improvements, each addressing a different failure mode:

**BM25 (keyword retrieval)** — `rank_bm25` builds an inverted index over the
corpus. At query time it scores exact token matches. "38 Commercial Banks" and
"seventy-seven (77) staff" appear on exactly one page across 300 pages — BM25
ranks that page first trivially. Dense retrieval had no way to exploit this.

**Reciprocal Rank Fusion (RRF)** — merges the dense and BM25 ranked lists without
needing to normalise incompatible scores. `RRF(d) = 1/(60 + rank_dense) + 1/(60 + rank_bm25)`.
Documents that rank well in both lists float to the top.

**Cross-encoder reranker** — `cross-encoder/ms-marco-MiniLM-L-6-v2` reads
`(query, passage)` pairs jointly, so it can compare "December 9, 2025" in the
passage against "December 2025 MPC meeting" in the query directly. The bi-encoder
used for indexing can't do this (it embeds query and passage separately). The
cross-encoder is too slow to run over the full corpus but fast enough to rerank
20–40 candidates.

""")

    if baseline_path.exists() and hybrid_path.exists():
        b = json.loads(baseline_path.read_text())
        h = json.loads(hybrid_path.read_text())
        st.markdown(f"""
| Metric | Baseline | Hybrid + Reranker | Delta |
|--------|----------|-------------------|-------|
| Recall@5 | {b['recall_at_k']:.3f} | **{h['recall_at_k']:.3f}** | +{h['recall_at_k']-b['recall_at_k']:.3f} |
| MRR | {b['mrr']:.3f} | **{h['mrr']:.3f}** | +{h['mrr']-b['mrr']:.3f} |
| Avg Faithfulness | {b['avg_faithfulness']:.2f} | **{h['avg_faithfulness']:.2f}** | +{h['avg_faithfulness']-b['avg_faithfulness']:.2f} |
| bank_supervision recall | 0.17 | **1.00** | +0.83 |
""")

    st.markdown("""
---

## Constraints honoured throughout

- **Zero cost.** Embeddings and the vector store run locally. Generation and
  judging use Groq's free tier (llama-3.1-8b-instant, 500k tokens/day).
- **No secrets in the repo.** API keys live in a gitignored `.env`.
- **CBK PDFs never committed.** The manifest is the reproducible source of truth;
  the corpus stays local.
- **Cite-only generation.** The prompt instructs the model to answer only from
  retrieved passages and say "not found in the provided sources" when they don't
  contain the answer. The faithfulness metric enforces this.

---

## What's left to improve

The 7 remaining misses share a pattern: the answer is a specific number buried
on page 2 of a 3-page document (FX reserves, NPL ratio), and the chunk boundary
happens to split that sentence. **Sentence-aware chunking** — splitting on sentence
boundaries rather than word count — would keep "USD 7,101 million (3.8 months of
import cover)" in a single chunk. That's the honest next step.
""")
