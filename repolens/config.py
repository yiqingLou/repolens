"""All the knobs live here so we don't hardcode stuff everywhere."""

import os
from pathlib import Path

# where we keep cloned repos + the local vector db
DATA_DIR = Path(os.environ.get("REPOLENS_DATA_DIR", Path.home() / ".repolens"))
REPOS_DIR = DATA_DIR / "repos"
QDRANT_DIR = DATA_DIR / "qdrant"

# embedding model (downloaded from Hugging Face on first run)
# "hashing" = offline test embedder, no download, way worse quality
EMBED_MODEL = os.environ.get("REPOLENS_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# ollama settings - run `ollama pull qwen2.5-coder:7b` first
OLLAMA_URL = os.environ.get("REPOLENS_OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("REPOLENS_OLLAMA_MODEL", "qwen2.5-coder:7b")

# chunking
MAX_CHUNK_LINES = 80       # functions longer than this get split into windows
FIXED_CHUNK_CHARS = 1500   # only used by the baseline fixed-size chunker
FIXED_CHUNK_OVERLAP = 200

# retrieval
TOP_K = 8

# skip junk folders / files we never want to index
SKIP_DIRS = {".git", "node_modules", "venv", ".venv", "__pycache__", "dist", "build", ".tox", ".mypy_cache"}
MAX_FILE_BYTES = 300_000   # skip giant generated files

# tests crowd out real source code in results, so skip them unless --include-tests
TEST_DIRS = {"tests", "test", "testing"}
