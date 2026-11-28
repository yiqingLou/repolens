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
EMBED_MODEL = os.environ.get("REPOLENS_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# cross-encoder reranker (~90 MB, runs fine on CPU)
# try "BAAI/bge-reranker-base" (~1.1 GB) if you want a stronger one
# "none" = skip reranking (hybrid-rerank then behaves like hybrid)
RERANK_MODEL = os.environ.get("REPOLENS_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# ollama settings - run `ollama pull qwen2.5-coder:7b` first
OLLAMA_URL = os.environ.get("REPOLENS_OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("REPOLENS_OLLAMA_MODEL", "qwen2.5-coder:7b")
OLLAMA_NUM_CTX = int(os.environ.get("REPOLENS_OLLAMA_NUM_CTX", "8192"))  # context window in tokens

# agent
AGENT_MAX_STEPS = 6          # max tool-calling rounds before we force a final answer
AGENT_TOOL_RESULT_CHARS = 3500  # cap each tool result so a 7B model's context doesn't overflow

# chunking
MAX_CHUNK_LINES = 80       # functions longer than this get split into windows
FIXED_CHUNK_CHARS = 1500   # only used by the baseline fixed-size chunker
FIXED_CHUNK_OVERLAP = 200

# retrieval
TOP_K = 8                  # how many chunks the LLM sees
CANDIDATES = 30            # how many each retriever (vector / bm25) brings to the fusion step
RRF_K = 60                 # standard constant from the RRF paper, bigger = flatter ranking
RERANK_MAX_CHARS = 2000    # cross-encoders only read ~512 tokens anyway
DEFAULT_MODE = "graph"
MODES = ["vector", "bm25", "hybrid", "hybrid-rerank", "graph"]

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
MAX_INDEX_FILES = int(os.environ.get("REPOLENS_MAX_INDEX_FILES", "3000"))  # refuse giant repos on the server

# skip junk folders / files we never want to index
SKIP_DIRS = {".git", "node_modules", "venv", ".venv", "__pycache__", "dist", "build", ".tox", ".mypy_cache"}
MAX_FILE_BYTES = 300_000   # skip giant generated files

# tests crowd out real source code in results, so skip them unless --include-tests
TEST_DIRS = {"tests", "test", "testing", "__tests__", "__mocks__"}
