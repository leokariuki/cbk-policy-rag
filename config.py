"""Central configuration: paths + tunable parameters.

Why a config module instead of scattered constants? Every milestone tweaks
these (chunk size, k, model names) and the eval story depends on changing ONE
knob at a time and measuring it. Keeping them here makes each experiment a
one-line diff.
"""
from pathlib import Path

# --- Paths ---------------------------------------------------------------
ROOT = Path(__file__).parent
DATA = ROOT / "data"
RAW_DIR = DATA / "raw"                 # downloaded PDFs (gitignored)
PROCESSED_DIR = DATA / "processed"     # corpus.jsonl (gitignored)
CHROMA_DIR = DATA / "chroma"           # vector store (gitignored, rebuildable)
MANIFEST = DATA / "manifest.csv"       # source-of-truth list of CBK documents
CORPUS = PROCESSED_DIR / "corpus.jsonl"
EVAL_SET = ROOT / "eval" / "eval_set.csv"

# --- Chunking (M1) -------------------------------------------------------
CHUNK_WORDS = 220          # target chunk size in words
CHUNK_OVERLAP_WORDS = 40   # overlap so answers spanning a boundary survive

# --- Embeddings + retrieval (M2) -----------------------------------------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # small, fast, local
RETRIEVE_K = 5             # how many chunks to retrieve per query

# --- Generation + judge (M4+) --------------------------------------------
# llama-3.1-8b-instant: 500k TPD on free tier vs 100k for 70b — better for eval loops.
# Quality is slightly lower but sufficient for citation-grounded generation and judging.
GROQ_MODEL = "llama-3.1-8b-instant"
JUDGE_MODEL = "llama-3.1-8b-instant"

# Seconds to sleep between consecutive Groq calls to stay under 6k TPM free-tier limit.
GROQ_CALL_DELAY = 1.0
