# CLAUDE.md — CBK Policy RAG

Project context for Claude Code. Read this at the start of every session.

## What this project is

A retrieval-augmented generation (RAG) system that answers questions about
Kenyan monetary policy, banking supervision, and payments — grounded in the
Central Bank of Kenya's own published reports, with every answer citing the
exact source document and page. It is a portfolio project demonstrating
production AI-engineering skills, targeted at data/AI roles (CBK included).

The headline of this project is **evaluation**, not the chatbot. The thing being
demonstrated is: "here is how I measured retrieval and answer quality, here is
the change I made, here is the metric improving." Optimise every decision for
making that before/after story provable.

## Hard constraints (do not violate)

- **Zero cost. No paid APIs, ever.** Embeddings run locally
  (`sentence-transformers`), the vector store is local (Chroma), and generation
  + LLM-as-judge use a free-tier API (Groq or Google Gemini). If a task seems to
  need a paid service, stop and flag it — there is a free path.
- **Provenance / copyright.** Source PDFs belong to CBK. Never commit them to
  git (they are gitignored). Never bake CBK document text into a publicly hosted
  demo. The repo is the public artifact; the corpus stays local. A public demo,
  if any, runs over a small sample with a "demonstration only" notice.
- **No secrets in the repo.** API keys live in a gitignored `.env`, read via
  environment variables. Never hard-code or commit a key.

## Architecture

```
PDFs (CBK) -> extract+clean -> chunk -> embed -> Chroma
question -> embed -> retrieve (dense + BM25) -> rerank -> cite-only prompt -> answer
                                    |
              eval harness <- fixed Q/A set -> retrieval & faithfulness metrics
```

## Current state & milestone roadmap

- **M1 — ingest -> clean -> chunk — DONE.** Produces `data/processed/corpus.jsonl`.
  Code in `src/clean.py` (boilerplate stripping + de-hyphenation), `src/chunk.py`
  (220-word overlapping chunks), `src/ingest.py`, `scripts/run_milestone1.py`.
- **M2 — embeddings + Chroma + naive dense retrieval.** Build an index over
  `corpus.jsonl`; a `retrieve(query, k)` returning chunks with their metadata.
- **M3 — eval set.** Expand `eval/eval_set.csv` to 20–30 grounded Q/A pairs with
  source doc + page. This is ground truth; treat it as load-bearing.
- **M4 — evaluation harness.** Retrieval metrics (is the gold chunk in top-k:
  recall@k, MRR) and answer metrics (faithfulness/groundedness via LLM-as-judge).
  Reference RAGAS for metric definitions; a lighter local implementation is fine.
- **M5 — improve & measure.** Semantic/structure-aware chunking, hybrid
  (dense + BM25) retrieval, a reranker, better prompts. Every change must be
  justified by a metric move against the eval set. Keep M1's naive version as the
  baseline to compare against.
- **M6 — thin Streamlit UI + engineering writeup.**

When starting a milestone, build it the same way M1 was built: small focused
modules in `src/`, a runnable entrypoint, and a printed summary to sanity-check.

## Conventions

- **Baseline first, then improve.** Never replace a naive component without first
  having it working and measured. The naive version is the control.
- **Citations carry page numbers.** Every chunk keeps `source_id`, `title`,
  `page_number`. Answers must cite document + page. Do not drop this metadata.
- **Cite-only generation.** The generation prompt must instruct the model to
  answer *only* from retrieved passages and to say "not found in the provided
  sources" when they don't contain the answer. Guarding against hallucination is
  a first-class requirement, not a nicety.
- **Config over constants.** Tunable values (chunk size, k, model names) live in
  `config.py`, not scattered as literals.
- **Plain, dependency-light Python.** Standard library + the few packages in
  `requirements.txt`. Justify any new dependency. Type hints and short
  docstrings explaining *why*, matching the existing style in `src/`.
- **Keep `data/raw/` and `data/processed/` out of git.** The manifest is the
  reproducible source of truth for the corpus.

## Build & run

```bash
pip install -r requirements.txt
python scripts/run_milestone1.py              # download + clean + chunk
python scripts/run_milestone1.py --no-download  # reprocess local PDFs
```

## Project layout

```
config.py                 # paths + tunable parameters
data/manifest.csv         # source-of-truth list of CBK documents
data/raw/                 # downloaded PDFs (gitignored)
data/processed/           # corpus.jsonl (gitignored)
eval/eval_set.csv         # ground-truth Q/A set
src/ingest.py             # download PDFs from manifest
src/clean.py              # extract + boilerplate-strip + de-hyphenate
src/chunk.py              # overlapping word-based chunking
scripts/run_milestone1.py # M1 entrypoint
```

## Always / never

- ALWAYS preserve source + page metadata through every stage.
- ALWAYS keep the naive baseline so improvements can be measured against it.
- NEVER commit CBK PDFs or any API key.
- NEVER add a paid service when a free local/free-tier path exists.
- NEVER let the generator answer from outside the retrieved passages.
