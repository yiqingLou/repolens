"""All the knobs live here so we don't hardcode stuff everywhere."""

import os
from pathlib import Path

# where we keep cloned repos + the local vector db + bm25 indexes
# (paths are functions so the eval runner can point everything at a separate folder)
DATA_DIR = Path(os.environ.get("REPOLENS_DATA_DIR", Path.home() / ".repolens"))


def repos_dir():
    return DATA_DIR / "repos"


def qdrant_dir():
    return DATA_DIR / "qdrant"


def bm25_dir():
    return DATA_DIR / "bm25"


def graph_dir():
    return DATA_DIR / "graph"


def manifest_path():
    return DATA_DIR / "manifest.json"


def use_data_dir(new_dir):
    """switch every path at once (eval uses its own folder so it doesn't touch your normal index)"""
    global DATA_DIR
    DATA_DIR = Path(new_dir)


# embedding model (downloaded from Hugging Face on first run)
# "hashing" = offline test embedder, no download, way worse quality
# "none"    = lite mode: no vectors at all, search is keyword (BM25) + call graph only.
#             needs no ML model and little memory, so it fits a small free server
EMBED_MODEL = os.environ.get("REPOLENS_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# cross-encoder reranker (~90 MB, runs fine on CPU)
# try "BAAI/bge-reranker-base" (~1.1 GB) if you want a stronger one
# "none" = skip reranking (hybrid-rerank then behaves like hybrid)
RERANK_MODEL = os.environ.get("REPOLENS_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# ollama settings - run `ollama pull qwen2.5-coder:7b` first
OLLAMA_URL = os.environ.get("REPOLENS_OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("REPOLENS_OLLAMA_MODEL", "qwen2.5-coder:7b")
OLLAMA_NUM_CTX = int(os.environ.get("REPOLENS_OLLAMA_NUM_CTX", "8192"))  # context window in tokens

# which LLM answers questions:
#   "ollama" = the local model above (default)
#   "openai" = any OpenAI-compatible cloud API. examples for REPOLENS_LLM_BASE_URL:
#              Groq    https://api.groq.com/openai/v1
#              Gemini  https://generativelanguage.googleapis.com/v1beta/openai
LLM_PROVIDER = os.environ.get("REPOLENS_LLM_PROVIDER", "ollama")
LLM_BASE_URL = os.environ.get("REPOLENS_LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = os.environ.get("REPOLENS_LLM_API_KEY", "")   # never commit this, set it on the server
LLM_MODEL = os.environ.get("REPOLENS_LLM_MODEL", "")       # model names change often, copy one from the provider's list
LLM_MAX_TOKENS = int(os.environ.get("REPOLENS_LLM_MAX_TOKENS", "1500"))

# how much retrieved code goes into one prompt (chars; ~4 chars per token)
PROMPT_MAX_CHARS = int(os.environ.get("REPOLENS_PROMPT_MAX_CHARS", "20000"))
PROMPT_SNIPPET_CHARS = 4000

# agent
# max tool-calling rounds before we force a final answer
AGENT_MAX_STEPS = int(os.environ.get("REPOLENS_AGENT_MAX_STEPS", "6"))
# cap each tool result so a small model's context (or a free tier's tokens-per-minute) doesn't overflow
AGENT_TOOL_RESULT_CHARS = int(os.environ.get("REPOLENS_AGENT_TOOL_RESULT_CHARS", "3500"))

# chunking
MAX_CHUNK_LINES = 80       # functions longer than this get split into windows
FIXED_CHUNK_CHARS = 1500   # only used by the baseline fixed-size chunker
FIXED_CHUNK_OVERLAP = 200

# retrieval
TOP_K = 8                  # how many chunks the LLM sees
CANDIDATES = 30            # how many each retriever (vector / bm25) brings to the fusion step
RRF_K = 60                 # standard constant from the RRF paper, bigger = flatter ranking
RERANK_MAX_CHARS = 2000    # cross-encoders only read ~512 tokens anyway
# default = keyword search + call graph. on the 140-question benchmark it beat the full neural pipeline
# (Recall@1 62% vs 56%) at ~1000x lower latency, so that's what runs unless you ask for another mode.
# set REPOLENS_DEFAULT_MODE=graph to get embeddings + reranker + call graph back
DEFAULT_MODE = os.environ.get("REPOLENS_DEFAULT_MODE", "keyword-graph")
MODES = ["vector", "bm25", "hybrid", "hybrid-rerank", "graph", "keyword-graph"]

# call graph mode
GRAPH_SEEDS = 10              # expand the neighbors of the top 10 fused hits
GRAPH_NEIGHBORS_PER_SEED = 2  # callers + callees each, per seed
GRAPH_ROUTED_MAX = 5          # for "who calls X" questions, how many graph answers go straight to the top

# web server
SERVER_HOST = os.environ.get("REPOLENS_HOST", "127.0.0.1")
SERVER_PORT = int(os.environ.get("REPOLENS_PORT", "8000"))
# which websites may call the API from a browser (the Next.js dev server by default)
CORS_ORIGINS = os.environ.get("REPOLENS_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
MAX_QUESTION_CHARS = 500
# folder with the built web UI (web/out). when set, the API server also serves the website,
# so a deployment is one service on one URL. empty = API only (use `npm run dev` for the UI)
WEB_DIR = os.environ.get("REPOLENS_WEB_DIR", "")


def _flag(name, default):
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


# --- public-server settings (all off / generous by default so local use is never limited) ---
RATE_LIMIT_ENABLED = _flag("REPOLENS_RATE_LIMIT", "off")
# behind a host's proxy (Render, Cloud Run...) the real visitor IP is in the X-Forwarded-For header.
# only turn this on when there IS a proxy, otherwise anyone can fake the header and dodge the limits
TRUST_PROXY = _flag("REPOLENS_TRUST_PROXY", "off")
ASK_PER_MINUTE = int(os.environ.get("REPOLENS_ASK_PER_MINUTE", "6"))        # per visitor, ask + agent together
ASK_PER_DAY = int(os.environ.get("REPOLENS_ASK_PER_DAY", "60"))            # per visitor
SEARCH_PER_MINUTE = int(os.environ.get("REPOLENS_SEARCH_PER_MINUTE", "30"))  # per visitor
ADD_REPO_PER_DAY = int(os.environ.get("REPOLENS_ADD_REPO_PER_DAY", "3"))    # per visitor
# everyone together: LLM calls per day. keep it under the provider's free daily quota.
# an ask costs 1, an agent run costs AGENT_COST (it makes several LLM calls)
LLM_CALLS_PER_DAY = int(os.environ.get("REPOLENS_LLM_CALLS_PER_DAY", "700"))
AGENT_COST = 5
ALLOW_ADD_REPOS = _flag("REPOLENS_ALLOW_ADD", "on")   # off = visitors can only use the repos already indexed
ALLOW_AGENT = _flag("REPOLENS_ALLOW_AGENT", "on")
MAX_INDEX_FILES = int(os.environ.get("REPOLENS_MAX_INDEX_FILES", "3000"))  # refuse giant repos on the server

# skip junk folders / files we never want to index
SKIP_DIRS = {".git", "node_modules", "venv", ".venv", "__pycache__", "dist", "build", ".tox", ".mypy_cache"}
MAX_FILE_BYTES = 300_000   # skip giant generated files

# tests crowd out real source code in results, so skip them unless --include-tests
TEST_DIRS = {"tests", "test", "testing", "__tests__", "__mocks__"}
