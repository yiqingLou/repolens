# RepoLens

Ask questions about any GitHub repo in plain English. Answers cite exact files and line numbers.

> Status: **Week 4 — web app.** FastAPI backend with streaming answers + a Next.js chat UI. Deployment comes next.

Languages: **Python, JavaScript, TypeScript** (`.py .js .jsx .mjs .cjs .ts .tsx`).

## How it works

```
index:  repo URL -> git clone -> tree-sitter chunks (one per function / method / class / type)
                 -> embeddings -> local Qdrant
                 -> BM25 keyword index over the same chunks
                 -> call graph (who calls what) -> SQLite

ask:    question -> vector top 30 + BM25 top 30 -> Reciprocal Rank Fusion
                 -> + callers/callees of the top 10 (call graph)
                 -> cross-encoder rerank -> top 8 -> Ollama answers with [file:line] citations
        "who calls X?" / "what does X call?" -> answered straight from the call graph

agent:  question -> LLM calls tools in a loop (search_code, read_file, grep, find_references, call_graph, list_files)
                 -> answers once it has evidence, with [file:line] citations
```

### Call graph

While tree-sitter walks each function, the chunker records every call inside it (`self.send(...)` -> `self.send`, `parse(x)` -> `parse`, `obj.copy()` -> `.copy`). At index time each call is resolved to a function:

| Call | Resolved to |
| --- | --- |
| `self.x()` / `this.x()` | `x` on the same class (or same object, for express-style `res.x = function`) |
| `x()` | `x` in the same file, else anywhere if at most 3 functions are named `x` |
| `obj.x()` | only when exactly one `x` exists (in the file, else in the repo); otherwise skipped |

Ambiguous calls (`get`, `__init__`, `obj.copy()` with 5 `copy` methods) are skipped on purpose: a missing edge is better than a wrong one. Edges live in SQLite (`symbols` + `calls` tables, one file per repo).

Retrieval uses it two ways: neighbors of the top hits join the rerank candidates, and questions worded like "which functions call X" / "what does X call" put X's callers / callees at the top.

### Retrieval modes (`--mode`)

| Mode | What it does |
| --- | --- |
| `vector` | embeddings only (week 1) |
| `bm25` | keyword only; code-aware tokenizer splits `resolve_redirects` / `resolveRedirects` into words and stems them |
| `hybrid` | vector + BM25, merged with Reciprocal Rank Fusion |
| `hybrid-rerank` | hybrid, then a cross-encoder re-scores the fused top 30 |
| `graph` (default) | hybrid-rerank + call graph expansion + relationship-question routing; falls back to `hybrid-rerank` if the index has no graph |

### Chunking (`--strategy`)

| Strategy | What it does |
| --- | --- |
| `ast` (default) | tree-sitter splits code by function / method / class header (+ interfaces, types, enums in TS); decorators, docstrings and JSDoc kept; express-style `res.send = function` and `const f = () =>` count as functions; long functions split into windows that repeat the signature |
| `fixed` | baseline: every 1500 chars with 200 overlap, no idea about code structure |

### Agent mode

`ask` retrieves once and answers. If that one retrieval misses, the answer is stuck with it.
`agent` lets the LLM drive: it searches, reads whole functions, greps exact names, and looks up callers until it's confident. It uses Ollama tool calling, so it stays free and local.

| Tool | Does |
| --- | --- |
| `search_code(query)` | hybrid retrieval, returns top hits with their first lines |
| `read_file(path, start_line, end_line)` | exact lines with line numbers (indexed files only) |
| `grep(pattern)` | regex over all indexed files |
| `find_references(symbol)` | where a function/class is used, with the function each use sits in |
| `call_graph(symbol, direction)` | callers or callees straight from the call graph |
| `list_files(prefix)` | what files exist |

Guard rails: max 6 tool rounds then a forced answer, repeated calls are blocked, tool output is capped so a 7B model's context doesn't overflow, and tool errors go back to the model as text instead of crashing.

## Web app

Two processes: the Python API (`repolens/server.py`, FastAPI) and the Next.js UI (`web/`).

```bash
# terminal 1 - API on http://127.0.0.1:8000  (interactive docs at /docs)
python -m repolens serve

# terminal 2 - UI on http://localhost:3000   (needs Node.js 20+)
cd web
npm install
npm run dev
```

What the UI does:

- Add a repo by name; it indexes in the background with a live progress bar
- Ask in two modes: **Ask** (one search, streamed answer) or **Agent** (multi-step, each tool call shown as it happens)
- Every `[file:lines]` citation in an answer is a link to those exact lines on GitHub, pinned to the indexed commit
- The code that was searched is listed under each answer; cited snippets open with real line numbers
- If Ollama isn't running, search still works: you get the matching code and a clear message instead of a blank page

### API

| Endpoint | What it does |
| --- | --- |
| `GET /api/health` | server status, and whether Ollama + the model are available |
| `GET /api/repos` | indexed repos, plus ones in progress (`status`, `stage`, `progress`) |
| `POST /api/repos` `{repo}` | queue a repo for indexing, returns `202` right away |
| `POST /api/search` `{repo, question, mode?, top_k?}` | retrieval only, JSON |
| `POST /api/ask` `{repo, question, mode?}` | streamed answer (Server-Sent Events): `meta`, `sources`, `token`..., `done` |
| `POST /api/agent` `{repo, question}` | streamed agent run: `meta`, `step`..., `answer`, `done` |

Design notes:

- **Background indexing**: `POST /api/repos` only puts the repo on a queue. One worker thread indexes repos one at a time (embedding is CPU-bound, so two at once would just make both slow). The UI polls `GET /api/repos` for progress.
- **Thread safety**: questions are answered while another thread is indexing. The slow part of indexing (chunking, embedding) touches nothing shared; the final writes (Qdrant, BM25, call graph, manifest) happen under one lock that retrieval also takes, so a search never sees a half-written index. The embedder and reranker lock per batch, because their tokenizer can't be called from two threads at once.
- **Streaming**: retrieval runs before the stream starts, so a bad request is still a normal HTTP error. Sources are sent before the first token, so the UI can show code even if the LLM fails mid-answer.
- **Input checks**: repo names must match GitHub's owner/name shape (no `..`, no leading `-`), questions are capped at 500 characters, and repos over 3000 source files are refused.

Config: `REPOLENS_HOST`, `REPOLENS_PORT`, `REPOLENS_CORS_ORIGINS` (API); `NEXT_PUBLIC_API_URL` in `web/.env.local` (UI, see `web/.env.example`).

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

# retrieval only - fast, no LLM. first run downloads the reranker, ~90 MB
python -m repolens search psf/requests "how are redirects resolved?"
python -m repolens search psf/requests "how are redirects resolved?" --mode vector   # compare

# single-shot answer with citations + GitHub links
python -m repolens ask psf/requests "how are redirects resolved?"

# multi-step agent
python -m repolens agent psf/requests "who calls resolve_proxies and why?"

python -m repolens list

# web API (see "Web app" above)
python -m repolens serve
```

Indexes built before week 3 have no call graph (and week 1 ones no BM25): re-run `index` once. Without a graph, `graph` mode quietly behaves like `hybrid-rerank`.

Options:

- `--include-tests` on `index`: test files are skipped by default (they crowd out real source)
- `--ref <sha>` on `index`: pin to a commit
- `--embed-model hashing`: offline toy embedder, no download; only for tests/CI
- `--top-k N` on `search` / `ask`, `--max-steps N` on `agent`

Environment variables (see `repolens/config.py`): `REPOLENS_DATA_DIR`, `REPOLENS_EMBED_MODEL`, `REPOLENS_RERANK_MODEL` (`none` to skip reranking, or `BAAI/bge-reranker-base` for a stronger one), `REPOLENS_OLLAMA_URL`, `REPOLENS_OLLAMA_MODEL`, `REPOLENS_OLLAMA_NUM_CTX`.

## Evaluation

`eval/questions.jsonl` holds **140 hand-checked questions over 7 repos**, 20 each, every one pinned to a commit with ground-truth file + line ranges: 5 Python (requests, flask, click, httpx, fastapi), 1 JavaScript (express), 1 TypeScript (hono).

- Types: 56 location ("where is X done"), 49 understanding ("how does X work"), 35 relationship ("who calls X" / "what does X call")
- 92 are paraphrased: they describe the code in plain words without naming the function, which is the hard case for keyword search
- `python eval/validate_questions.py eval/questions.jsonl --repos-dir ~/.repolens/eval/repos` re-checks every range against the source

```bash
python -m repolens eval                                      # retrieval, all configs (~10-20 min first run)
python -m repolens eval --configs C,D                        # does the call graph help? (watch the relationship slice)
python -m repolens eval --configs D --limit 10               # quick check
python -m repolens eval --configs D --with-answers --with-agent   # ask vs agent answer quality (slow, needs Ollama)
```

A hit = a retrieved chunk in the same file whose lines overlap a ground-truth range. The eval indexes every repo at its pinned commit in a separate folder (`~/.repolens/eval`), so your normal index is untouched. Results are saved to `eval/results/` as markdown + JSON (every question's top hits, for debugging misses).

### Results

Fill in from `eval/results/` after running on your machine:

| Config | Recall@1 | Recall@8 | MRR | p50 ms |
| --- | --- | --- | --- | --- |
| A. Fixed-size chunks + vector (baseline) | | | | |
| B. AST chunks + vector | | | | |
| B2. AST chunks + BM25 only | | | | |
| C0. AST chunks + hybrid (RRF) | | | | |
| C. AST chunks + hybrid + rerank | | | | |
| D. C + call graph | | | | |

| Method | Answer hit | Cite prec. | Avg tool calls |
| --- | --- | --- | --- |
| ask on config D | | | 1 retrieval |
| agent | | | |

## Tests

```bash
pytest -q
```

## Layout

```
repolens/
  config.py      settings
  repo.py        clone / fetch a commit + walk files
  chunker.py     ast (python / js / ts) + fixed chunkers, records calls per function
  embedder.py    sentence-transformers + offline hashing fallback
  store.py       local Qdrant wrapper
  bm25.py        code-aware tokenizer + BM25 index
  graph.py       call graph: build from chunks, store + query in SQLite
  reranker.py    cross-encoder reranker
  indexer.py     index side: chunk -> embed -> vectors + BM25 + call graph
  retriever.py   query side: vector / bm25 / hybrid (RRF) / hybrid-rerank / graph
  llm.py         Ollama chat (with tool calling)
  agent.py       tool-calling agent loop + its tools
  evaluate.py    eval runner + report
  server.py      FastAPI: background indexing queue, search, streaming ask + agent
  cli.py         commands
eval/
  questions.jsonl          140 questions, 7 repos (python, js, ts)
  validate_questions.py    ground-truth checker
tests/
web/                       Next.js UI (src/components, src/lib)
```

## Roadmap

- [x] Week 1: skeleton — clone, AST chunking, vector search, Ollama answers
- [x] Week 2: BM25 + RRF + reranker, 100-question eval set, configs A/B/C, agent mode
- [x] Week 3: call graph + 1-hop expansion, JS/TS support, config D
- [x] Week 4: FastAPI + Next.js UI
- [ ] Week 5: incremental indexing, rate limits, CI evals, deploy
- [ ] Week 6: launch
