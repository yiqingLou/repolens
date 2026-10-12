# RepoLens

Ask questions about any GitHub repo in plain English. Answers cite exact files and line numbers.

> Status: **Week 1 — skeleton.** CLI only, Python repos only. Hybrid search, evals, call graph, and the web UI come next.

## How it works (so far)

```
repo URL -> git clone -> tree-sitter chunks (one per function / method / class)
         -> embeddings -> local Qdrant -> top-k search -> Ollama answers with [file:line] citations
```

Two chunking strategies are built in so they can be compared in evals:

| Strategy | What it does |
| --- | --- |
| `ast` (default) | tree-sitter splits code by function / method / class header; decorators and docstrings kept; long functions split into windows that repeat the signature |
| `fixed` | baseline: every 1500 chars with 200 overlap, no idea about code structure |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# LLM (free, local) - https://ollama.com
ollama pull qwen2.5-coder:7b
```

## Usage

```bash
# index a repo (first run downloads the embedding model, ~90 MB)
python -m repolens index psf/requests

# retrieval only - fast, no LLM, good for debugging
python -m repolens search psf/requests "how are redirects resolved?"

# full answer with citations + GitHub links
python -m repolens ask psf/requests "how are redirects resolved?"

# baseline chunking, for comparison
python -m repolens index psf/requests --strategy fixed
python -m repolens search psf/requests "how are redirects resolved?" --strategy fixed

python -m repolens list
```

Options:

- `--include-tests` on `index`: test files are skipped by default (they crowd out real source)
- `--embed-model hashing`: offline toy embedder, no download; only for tests/CI
- `--top-k N` on `search` / `ask`

Environment variables (see `repolens/config.py`): `REPOLENS_DATA_DIR`, `REPOLENS_EMBED_MODEL`, `REPOLENS_OLLAMA_URL`, `REPOLENS_OLLAMA_MODEL`.

## Tests

```bash
pytest -q
```

## Layout

```
repolens/
  config.py     settings
  repo.py       clone + walk files
  chunker.py    ast + fixed chunkers
  embedder.py   sentence-transformers + offline hashing fallback
  store.py      local Qdrant wrapper
  indexer.py    index + retrieve glue
  llm.py        Ollama prompt + call
  cli.py        commands
tests/test_chunker.py
```

## Roadmap

- [x] Week 1: skeleton — clone, AST chunking, vector search, Ollama answers
- [ ] Week 2: BM25 + RRF + reranker, 100-question eval set, configs A/B/C
- [ ] Week 3: call graph + 1-hop expansion, JS/TS support, config D
- [ ] Week 4: FastAPI + Next.js UI
- [ ] Week 5: incremental indexing, rate limits, CI evals, deploy
- [ ] Week 6: launch
