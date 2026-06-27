"""CBK Policy RAG — Streamlit UI (M6, polished)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CBK Policy RAG",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ---- typography & base ---- */
html, body, [class*="css"] { font-family: "Inter", "Segoe UI", sans-serif; }

/* ---- sidebar branding ---- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D2550 0%, #1B3A6B 100%);
    color: #FFFFFF;
}
[data-testid="stSidebar"] * { color: #FFFFFF !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.15); }
[data-testid="stSidebar"] .stMetric { background: rgba(255,255,255,0.08);
    border-radius: 10px; padding: 10px 14px; margin-bottom: 8px; }
[data-testid="stSidebar"] [data-testid="stMetricDelta"] svg { display:none; }

/* ---- hero banner ---- */
.hero {
    background: linear-gradient(135deg, #0D2550 0%, #1B3A6B 60%, #2B5BA8 100%);
    border-radius: 14px;
    padding: 32px 36px;
    margin-bottom: 24px;
    color: #FFFFFF;
}
.hero h1 { font-size: 2rem; font-weight: 700; margin: 0 0 6px 0; color:#fff; }
.hero p  { font-size: 1rem; opacity: 0.82; margin: 0; }

/* ---- example question pills ---- */
.pill-row { display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0 20px 0; }
.pill {
    background: #FFFFFF;
    border: 1.5px solid #1B3A6B;
    border-radius: 20px;
    padding: 6px 14px;
    font-size: 0.82rem;
    color: #1B3A6B;
    cursor: pointer;
    transition: all 0.15s;
}
.pill:hover { background: #1B3A6B; color: #FFFFFF; }

/* ---- answer card ---- */
.answer-card {
    background: #FFFFFF;
    border-left: 5px solid #1B3A6B;
    border-radius: 0 12px 12px 0;
    padding: 22px 26px;
    margin: 18px 0 24px 0;
    box-shadow: 0 2px 12px rgba(27,58,107,0.10);
    font-size: 1.05rem;
    line-height: 1.75;
    color: #1A1A2E;
}
.answer-label {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #1B3A6B;
    margin-bottom: 10px;
}

/* ---- chunk cards ---- */
.chunk-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 18px 22px;
    margin-bottom: 12px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.05);
}
.chunk-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 10px;
    flex-wrap: wrap;
}
.chunk-num {
    background: #1B3A6B;
    color: #FFFFFF;
    border-radius: 6px;
    width: 28px; height: 28px;
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 0.85rem; flex-shrink: 0;
}
.chunk-title { font-weight: 600; color: #1A1A2E; font-size: 0.9rem; }
.chunk-meta  { font-size: 0.78rem; color: #64748B; margin-top: 2px; }
.score-badge {
    margin-left: auto;
    border-radius: 20px;
    padding: 3px 11px;
    font-size: 0.78rem;
    font-weight: 600;
    flex-shrink: 0;
}
.score-high   { background: #D1FAE5; color: #065F46; }
.score-medium { background: #FEF3C7; color: #92400E; }
.score-low    { background: #FEE2E2; color: #991B1B; }
.chunk-text {
    font-size: 0.85rem;
    color: #374151;
    line-height: 1.65;
    border-top: 1px solid #F1F5F9;
    padding-top: 10px;
    margin-top: 4px;
    white-space: pre-wrap;
}
.cat-badge {
    display: inline-block;
    background: #EFF6FF;
    color: #1D4ED8;
    border-radius: 8px;
    padding: 2px 9px;
    font-size: 0.72rem;
    font-weight: 600;
}
.cat-badge-sup {
    background: #F0FDF4;
    color: #166534;
}

/* ---- methodology cards ---- */
.milestone-card {
    background: #FFFFFF;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
    padding: 22px 26px;
    margin-bottom: 16px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.04);
}
.milestone-badge {
    display: inline-block;
    background: #1B3A6B;
    color: #FFFFFF;
    border-radius: 8px;
    padding: 3px 12px;
    font-size: 0.78rem;
    font-weight: 700;
    margin-bottom: 10px;
}
.constraint-row {
    display: flex; gap: 10px; align-items: flex-start;
    margin-bottom: 10px;
}
.constraint-icon { font-size: 1.2rem; flex-shrink: 0; margin-top: 2px; }

/* ---- pipeline diagram ---- */
.pipeline {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0;
    margin: 20px 0;
}
.pipe-box {
    background: #FFFFFF;
    border: 2px solid #1B3A6B;
    border-radius: 10px;
    padding: 10px 16px;
    font-size: 0.82rem;
    font-weight: 600;
    color: #1B3A6B;
    text-align: center;
    white-space: nowrap;
}
.pipe-box-accent {
    background: #1B3A6B;
    color: #FFFFFF;
    border-color: #1B3A6B;
}
.pipe-arrow {
    color: #94A3B8;
    font-size: 1.2rem;
    padding: 0 6px;
}

/* ---- section header ---- */
.section-header {
    font-size: 1.25rem;
    font-weight: 700;
    color: #0D2550;
    border-bottom: 2px solid #E2E8F0;
    padding-bottom: 8px;
    margin: 28px 0 16px 0;
}

/* hide streamlit default chrome on buttons we don't want styled */
div[data-testid="stButton"] > button {
    border-radius: 8px;
    border: 1.5px solid #1B3A6B;
    color: #1B3A6B;
    background: transparent;
    font-size: 0.82rem;
    padding: 5px 12px;
}
div[data-testid="stButton"] > button:hover {
    background: #1B3A6B;
    color: #FFFFFF;
}
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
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

baseline_path = ROOT / "eval" / "results_baseline.json"
hybrid_path   = ROOT / "eval" / "results_hybrid.json"

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏦 CBK Policy RAG")
    st.markdown("*Retrieval-Augmented Generation over Central Bank of Kenya reports*")
    st.markdown("---")

    st.markdown("**📄 Corpus**")
    st.markdown(
        "3 × MPC Press Releases · 1 × MPS  \n"
        "2 × Bank Supervision Annual Reports  \n"
        "**780 chunks** · 6 documents"
    )
    st.markdown("---")

    st.markdown("**⚙️ Retrieval stack**")
    st.markdown(
        "Dense (MiniLM-L6) + BM25  \n"
        "→ RRF merge  \n"
        "→ Cross-encoder reranker"
    )
    st.markdown("---")

    st.markdown("**📊 Eval results (n=30)**")
    st.metric("Recall@5", "0.767", "+0.267 vs dense-only")
    st.metric("MRR", "0.646", "+0.344 vs dense-only")
    st.metric("Avg Faithfulness", "4.07 / 5.0", "+0.52 vs dense-only")
    st.markdown("---")

    st.caption("Source PDFs © Central Bank of Kenya. Not committed to git.")

# ── Cached loaders ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading retrieval models …")
def load_retriever():
    from src.hybrid import retrieve_hybrid
    return retrieve_hybrid

@st.cache_resource(show_spinner=False)
def load_generator():
    from src.generate import generate
    return generate

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_ask, tab_how = st.tabs(["💬  Ask", "⚙️  How it works"])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — ASK
# ═══════════════════════════════════════════════════════════════════════════════
with tab_ask:
    st.markdown("""
<div class="hero">
  <h1>CBK Policy RAG</h1>
  <p>Ask any question about Kenyan monetary policy or banking supervision.
  Every answer is grounded in CBK's own published reports and cites the exact
  source document and page number.</p>
</div>
""", unsafe_allow_html=True)

    # Example buttons
    st.markdown("**Try an example question:**")
    cols = st.columns(4)
    clicked = None
    for i, ex in enumerate(EXAMPLES):
        label = ex if len(ex) <= 52 else ex[:50] + "…"
        if cols[i % 4].button(label, key=f"ex_{i}"):
            clicked = ex

    st.markdown("")
    query = st.text_input(
        "Or type your own question",
        value=clicked or st.session_state.get("last_query", ""),
        placeholder="e.g. What was the CBR decision in February 2024?",
        label_visibility="collapsed",
    )

    if query:
        st.session_state["last_query"] = query
        retrieve_hybrid = load_retriever()
        generate        = load_generator()

        chunks, answer = None, None
        with st.status("Working …", expanded=True) as status:
            st.write("🔍 Retrieving relevant passages …")
            try:
                chunks = retrieve_hybrid(query, k=5)
            except Exception as e:
                st.error(f"Retrieval error: {e}")
                st.stop()

            st.write(f"✅ Retrieved {len(chunks)} passages from {len({c.source_id for c in chunks})} document(s)")
            st.write("✍️  Generating cited answer …")
            try:
                answer = generate(query, chunks)
            except Exception as e:
                st.error(f"Generation error: {e}")
                st.stop()

            status.update(label="Done", state="complete", expanded=False)

        # Answer card
        st.markdown(f"""
<div class="answer-card">
  <div class="answer-label">Answer</div>
  {answer.replace(chr(10), '<br>')}
</div>
""", unsafe_allow_html=True)

        # Retrieved passages
        st.markdown('<div class="section-header">Retrieved passages</div>',
                    unsafe_allow_html=True)

        for i, c in enumerate(chunks, start=1):
            # Score colouring — cross-encoder logits are arbitrary; bucket them
            s = c.score
            if s > 0:
                badge_cls, badge_lbl = "score-high",   f"Score {s:.2f}"
            elif s > -5:
                badge_cls, badge_lbl = "score-medium", f"Score {s:.2f}"
            else:
                badge_cls, badge_lbl = "score-low",    f"Score {s:.2f}"

            cat_cls  = "cat-badge-sup" if c.category == "bank_supervision" else ""
            cat_text = c.category.replace("_", " ").title()
            snippet  = c.text[:300].replace("<", "&lt;").replace(">", "&gt;")
            if len(c.text) > 300:
                snippet += " …"

            with st.expander(f"[{i}]  {c.title}  ·  p. {c.page_number}", expanded=(i == 1)):
                st.markdown(f"""
<div class="chunk-header">
  <div class="chunk-num">{i}</div>
  <div>
    <div class="chunk-title">{c.title}</div>
    <div class="chunk-meta">Page {c.page_number} &nbsp;·&nbsp; Year {c.year}
      &nbsp;·&nbsp; <span class="cat-badge {cat_cls}">{cat_text}</span>
    </div>
  </div>
  <span class="score-badge {badge_cls}">{badge_lbl}</span>
</div>
<div class="chunk-text">{snippet}</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — HOW IT WORKS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_how:
    st.markdown("""
<div class="hero">
  <h1>How it works</h1>
  <p>The headline of this project is <strong style="color:#F0C040">evaluation</strong>,
  not the chatbot. A baseline was measured, a specific change was made, and the
  metric moved. That's what distinguishes an engineering project from a demo.</p>
</div>
""", unsafe_allow_html=True)

    # ── Pipeline diagram ──────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Pipeline</div>', unsafe_allow_html=True)
    st.markdown("""
<div class="pipeline">
  <div class="pipe-box">CBK PDFs</div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-box">Clean<br><small>de-hyphenate<br>strip boilerplate</small></div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-box">Chunk<br><small>220 words<br>40 overlap</small></div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-box">Embed<br><small>MiniLM-L6<br>384-dim</small></div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-box pipe-box-accent">Chroma<br><small>vector store</small></div>
</div>
<div class="pipeline" style="margin-top:4px;">
  <div class="pipe-box pipe-box-accent">Question</div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-box">Dense<br>retrieve</div>
  <div class="pipe-arrow">+</div>
  <div class="pipe-box">BM25<br>retrieve</div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-box">RRF<br>merge</div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-box">Cross-encoder<br>rerank</div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-box pipe-box-accent">Groq LLM<br><small>cite-only prompt</small></div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-box pipe-box-accent">Cited<br>Answer</div>
</div>
""", unsafe_allow_html=True)

    # ── Milestones ────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Milestones</div>', unsafe_allow_html=True)

    milestones = [
        ("M1", "Ingest → Clean → Chunk",
         "Six CBK PDFs processed into 780 overlapping chunks. "
         "Two cleaning steps that matter: <b>de-hyphenation</b> (PDFs split "
         "&ldquo;infla-tion&rdquo; across a line break — a four-line regex "
         "joins them before embedding) and "
         "<b>boilerplate stripping</b> (&ldquo;Central Bank of Kenya&rdquo; on every "
         "page header becomes a noise n-gram without removal). Every chunk carries "
         "<code>source_id · title · page_number · category</code> — the metadata "
         "contract every downstream stage depends on."),
        ("M2", "Embeddings + Dense Retrieval (baseline)",
         "<b>all-MiniLM-L6-v2</b> (22 MB, local, zero cost) embeds each chunk into a "
         "384-dimensional vector stored in Chroma with cosine distance. "
         "<code>retrieve(query, k)</code> is the naive baseline — fast to build, "
         "easy to measure. The important thing at this stage is not quality; "
         "it's having a <b>working, measured control group</b>."),
        ("M3", "Eval Set — 30 Grounded Q/A Pairs",
         "Every answer is a verbatim figure from a specific <code>(source_id, page)</code>. "
         "A validation script confirmed all 30 appear in the corpus. "
         "8 date/number questions were deliberately included (the known weakness of dense "
         "retrieval). 6 bank-supervision questions from 130–170-page documents (the hard case). "
         "The eval set is treated as <b>load-bearing</b> — changing it invalidates all prior numbers."),
        ("M4", "Baseline Measurement",
         "Full eval loop: retrieve → generate → judge faithfulness (LLM-as-judge via Groq). "
         "Recall@5 = 0.500, MRR = 0.301, bank_supervision recall = 0.17. "
         "The diagnostic: 15 misses, mostly on date/number queries and specific pages "
         "buried in long documents. This is the control group."),
        ("M5", "Hybrid Retrieval + Cross-Encoder Reranker",
         "<b>BM25</b> (rank_bm25) scores exact token matches — "
         "&ldquo;38 Commercial Banks&rdquo; and &ldquo;seventy-seven (77) staff&rdquo; "
         "appear on exactly one page; BM25 ranks it first trivially. "
         "<b>RRF merge</b> combines dense and BM25 ranks without normalising incompatible scores: "
         "<code>RRF(d) = 1/(60 + rank_dense) + 1/(60 + rank_bm25)</code>. "
         "<b>Cross-encoder</b> (ms-marco-MiniLM-L-6) reads (query, passage) jointly, "
         "catching date matches that the bi-encoder missed. "
         "Result: Recall@5 0.50 → 0.77, bank_supervision 0.17 → 1.00."),
    ]

    for badge, title, body in milestones:
        st.markdown(f"""
<div class="milestone-card">
  <div class="milestone-badge">{badge}</div>
  <strong style="font-size:1rem; color:#0D2550;">{title}</strong>
  <p style="margin:10px 0 0 0; color:#374151; font-size:0.9rem; line-height:1.7;">{body}</p>
</div>
""", unsafe_allow_html=True)

    # ── Before/after chart ────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Before vs After</div>', unsafe_allow_html=True)

    if baseline_path.exists() and hybrid_path.exists():
        b = json.loads(baseline_path.read_text())
        h = json.loads(hybrid_path.read_text())

        # Numeric comparison table (styled)
        c1, c2, c3 = st.columns(3)
        for col, metric, b_val, h_val in [
            (c1, "Recall@5",        b["recall_at_k"],      h["recall_at_k"]),
            (c2, "MRR",             b["mrr"],               h["mrr"]),
            (c3, "Avg Faithfulness",b["avg_faithfulness"],  h["avg_faithfulness"]),
        ]:
            delta = h_val - b_val
            col.metric(metric, f"{h_val:.3f}", f"+{delta:.3f} vs baseline")

        # Altair grouped bar chart
        chart_data = pd.DataFrame([
            {"Metric": "Recall@5",        "System": "Baseline (dense)", "Score": b["recall_at_k"]},
            {"Metric": "Recall@5",        "System": "Hybrid + Reranker", "Score": h["recall_at_k"]},
            {"Metric": "MRR",             "System": "Baseline (dense)", "Score": b["mrr"]},
            {"Metric": "MRR",             "System": "Hybrid + Reranker", "Score": h["mrr"]},
            {"Metric": "Faithfulness/5",  "System": "Baseline (dense)", "Score": b["avg_faithfulness"] / 5},
            {"Metric": "Faithfulness/5",  "System": "Hybrid + Reranker", "Score": h["avg_faithfulness"] / 5},
            {"Metric": "BSD Recall",      "System": "Baseline (dense)", "Score": 0.17},
            {"Metric": "BSD Recall",      "System": "Hybrid + Reranker", "Score": 1.00},
        ])

        chart = (
            alt.Chart(chart_data)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("System:N", axis=alt.Axis(title=None, labelAngle=0), sort=None),
                y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1.05]),
                        axis=alt.Axis(title="Score (0–1)", grid=True, gridColor="#F1F5F9")),
                color=alt.Color("System:N",
                    scale=alt.Scale(domain=["Baseline (dense)", "Hybrid + Reranker"],
                                    range=["#94A3B8", "#1B3A6B"]),
                    legend=alt.Legend(orient="top", title=None)),
                column=alt.Column("Metric:N", title=None,
                    header=alt.Header(labelFontSize=13, labelFontWeight="bold",
                                      labelColor="#0D2550")),
                tooltip=["Metric", "System", alt.Tooltip("Score:Q", format=".3f")],
            )
            .properties(width=140, height=260)
            .configure_view(stroke=None)
            .configure_axis(labelFontSize=11, titleFontSize=12)
        )
        st.altair_chart(chart, use_container_width=False)

    # ── Constraints ───────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Design constraints</div>',
                unsafe_allow_html=True)

    constraints = [
        ("🆓", "<b>Zero cost</b>",
         "Embeddings and the vector store run locally. Generation uses Groq's free tier "
         "(llama-3.1-8b-instant, 500k tokens/day). No paid API anywhere."),
        ("🔒", "<b>No secrets in the repo</b>",
         "API keys live in a gitignored <code>.env</code>. The <code>.gitignore</code> "
         "enforces this mechanically."),
        ("📄", "<b>CBK PDFs never committed</b>",
         "<code>manifest.csv</code> is the reproducible source of truth. "
         "The bytes stay local — provenance and copyright."),
        ("✅", "<b>Cite-only generation</b>",
         "The system prompt instructs the model to answer only from retrieved passages "
         "and say &ldquo;not found&rdquo; when they don&apos;t contain the answer. "
         "The faithfulness metric enforces this."),
    ]

    for icon, title, body in constraints:
        st.markdown(f"""
<div class="constraint-row">
  <div class="constraint-icon">{icon}</div>
  <div style="font-size:0.9rem; color:#374151; line-height:1.65;">
    {title} — {body}
  </div>
</div>
""", unsafe_allow_html=True)

    # ── What's next ───────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Honest next step</div>',
                unsafe_allow_html=True)
    st.info(
        "**7 remaining misses** share one pattern: the answer is a specific number buried "
        "mid-paragraph on page 2 of a 3-page document, and the 220-word chunk boundary "
        "splits that sentence. **Sentence-aware chunking** — splitting on sentence boundaries "
        "rather than word count — would keep 'USD 7,101 million (3.8 months of import cover)' "
        "in a single chunk rather than across two. That's the honest, measurable next step.",
        icon="🔭",
    )
