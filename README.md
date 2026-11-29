# RepoLens

[![CI](https://github.com/yiqingLou/repolens/actions/workflows/ci.yml/badge.svg)](https://github.com/yiqingLou/repolens/actions/workflows/ci.yml)

Ask questions about any GitHub repo in plain English. Every answer cites the exact file and lines it came from, linked to GitHub at the indexed commit.

**Live demo: https://repolens-ye48.onrender.com** (free hosting: the first visit after a quiet period takes about a minute to wake up)

![RepoLens answering "Where are redirects handled?" for psf/requests, with file and line citations](docs/demo.jpg)

- **Function-level indexing** with tree-sitter (Python, JavaScript, TypeScript), not fixed-size text chunks
- **A call graph** built at index time, so "who calls this?" is a lookup instead of a guess
- **Two answer modes**: one search then an answer, or an agent that explores the repo with tools
- **A 140-question benchmark** over 7 open-source repos that every retrieval change is measured against
- **Runs free**: local model through Ollama, or any OpenAI-compatible cloud API; the public demo fits a 512 MB instance

## The result that shaped the design

I started with the standard RAG recipe (embeddings, hybrid search, a reranker) and built the benchmark to tune it. The benchmark said the recipe was the wrong tool for code search:

| Retrieval | Recall@1 | Recall@8 | Latency (p50) |
| --- | --- | --- | --- |
| Embeddings only | 31% | 74% | 11 ms |
| Embeddings + BM25 + reranker | 44% | 82% | 2 s |
| Embeddings + BM25 + reranker + call graph | 56% | 84% | 2 s |
| **BM25 + call graph (no ML models)** | **62%** | **87%** | **2 ms** |

Keyword search with a code-aware tokenizer plus a call graph beat the neural pipeline on every metric, about 1000x faster, so that is the default. The neural pipeline is still in the repo (`--mode graph`) and in the benchmark. Full numbers, per-question-type breakdown and the caveats are under [Results](#results).

## How it works

```mermaid
flowchart LR
  subgraph idx["Index (once per repo, incremental after that)"]
    repo[GitHub repo] --> chunks["tree-sitter:<br/>one chunk per function"]
    chunks --> keywords[BM25 keyword index]
    chunks --> callgraph[("Call graph<br/>SQLite")]
    chunks -. optional .-> vectors[("Embeddings<br/>Qdrant")]
  end
  subgraph qry["Question"]
    question[Question] --> search[BM25 top 30]
    search --> expand["Call graph:<br/>add callers / callees,<br/>route who-calls-X"]
    expand --> llm["LLM<br/>Ollama or cloud API"]
    llm --> answer["Answer with<br/>file:line citations"]
  end
  keywords --> search
  callgraph --> expand
```

Agent mode replaces the single search with a loop: the LLM calls tools (`search_code`, `read_file`, `grep`, `find_references`, `call_graph`, `list_files`) until it has evidence, then answers with citations.

The optional full pipeline (`--mode graph`) is: vector top 30 + BM25 top 30, merged with Reciprocal Rank Fusion, plus call graph neighbors, then a cross-encoder reranker.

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
| `graph` | hybrid-rerank + call graph expansion + relationship-question routing; falls back to `hybrid-rerank` if the index has no graph |
| `keyword-graph` (default) | BM25 + call graph only: no embedding model, no reranker. Best scores on the benchmark at about 2 ms per query. An index built with `REPOLENS_EMBED_MODEL=none` (lite mode) always behaves like this. |

### Chunking (`--strategy`)

| Strategy | What it does |
| --- | --- |
| `ast` (default) | tree-sitter splits code by function / method / class header (+ interfaces, types, enums in TS); decorators, docstrings and JSDoc kept; express-style `res.send = function` and `const f = () =>` count as functions; long functions split into windows that repeat the signature |
| `fixed` | baseline: every 1500 chars with 200 overlap, no idea about code structure |

### Agent mode

`ask` retrieves once and answers. If that one retrieval misses, the answer is stuck with it.
`agent` lets the LLM drive: it searches, reads whole functions, greps exact names, and looks up callers until it's confident. It uses tool calling, through local Ollama by default or any OpenAI-compatible cloud API.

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

## LLM providers

All model calls go through `repolens/llm.py`, which speaks two dialects and translates both to one internal message format:

| `REPOLENS_LLM_PROVIDER` | Talks to | Needs |
| --- | --- | --- |
| `ollama` (default) | a local model through Ollama | Ollama running |
| `openai` | any OpenAI-compatible API (Groq, Google Gemini, OpenRouter, ...) | `REPOLENS_LLM_BASE_URL`, `REPOLENS_LLM_API_KEY`, `REPOLENS_LLM_MODEL` |

Both support plain answers, streaming, and tool calling (agent mode). The prompt has a size budget (`REPOLENS_PROMPT_MAX_CHARS`): long snippets are cut and the lowest-ranked ones dropped, so a small local context window or a free tier's tokens-per-minute limit isn't blown.

## Incremental indexing

Re-indexing a repo only runs the embedding model on code that changed. Every chunk stores a hash of the exact text that was embedded:

- same chunk id and same hash: left alone
- same hash under a new id (the function moved because lines were added above it): the stored vector is copied, no model call
- new hash: embedded
- ids that no longer exist: deleted

The keyword index and call graph are rebuilt every time (they need no model and take about a second). `python -m repolens index owner/name --full` forces a rebuild from scratch. In the UI, "Check GitHub for new commits" does an incremental re-index.

## Rate limiting

Off by default, so local use is never limited. With `REPOLENS_RATE_LIMIT=on` the API applies sliding-window limits kept in memory: per visitor (questions per minute and per day, searches per minute, repos added per day) and one shared daily budget of LLM calls, where an agent run costs 5 because it makes several calls. Refused requests get `429` with a `Retry-After` header and a message the UI shows as is. `REPOLENS_TRUST_PROXY=on` reads the visitor IP from `X-Forwarded-For`; it must only be on behind a real proxy, otherwise anyone can fake the header and dodge the limits.

## CI

- `.github/workflows/ci.yml` (every push): unit tests, web lint + build, a retrieval regression gate that runs the two keyword configs on all 140 questions and fails if Recall@8 drops below 82%, and a job that builds the Docker image, starts it under a 512 MB memory limit and smoke-tests it.
- `.github/workflows/eval.yml` (when retrieval code or the question set changes, or on demand): the full benchmark with the real embedding model and reranker. The results table appears on the workflow run page.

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

# retrieval only - fast, no LLM
python -m repolens search psf/requests "how are redirects resolved?"
python -m repolens search psf/requests "how are redirects resolved?" --mode graph    # full neural pipeline, for comparison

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

Environment variables (see `repolens/config.py`): `REPOLENS_DATA_DIR`, `REPOLENS_EMBED_MODEL`, `REPOLENS_RERANK_MODEL` (`none` to skip reranking, or `BAAI/bge-reranker-base` for a stronger one), `REPOLENS_OLLAMA_URL`, `REPOLENS_OLLAMA_MODEL`, `REPOLENS_OLLAMA_NUM_CTX`. `REPOLENS_EMBED_MODEL=none` turns on lite mode (keyword + call graph, no models).

## Evaluation

`eval/questions.jsonl` holds **140 hand-checked questions over 7 repos**, 20 each, every one pinned to a commit with ground-truth file + line ranges: 5 Python (requests, flask, click, httpx, fastapi), 1 JavaScript (express), 1 TypeScript (hono).

- Types: 56 location ("where is X done"), 49 understanding ("how does X work"), 35 relationship ("who calls X" / "what does X call")
- 92 are paraphrased: they describe the code in plain words without naming the function, which is the hard case for keyword search
- `python eval/validate_questions.py eval/questions.jsonl --repos-dir ~/.repolens/eval/repos` re-checks every range against the source

```bash
python -m repolens eval                                      # retrieval, all configs (~10-20 min first run)
python -m repolens eval --configs C,D                        # does the call graph help? (watch the relationship slice)
python -m repolens eval --configs D --limit 10               # quick check
python -m repolens eval --embed-model none --rerank-model none --configs B2,L   # keyword configs only, no models, ~30 s
python -m repolens eval --configs D --with-answers --with-agent   # ask vs agent answer quality (slow, needs Ollama)
```

A hit = a retrieved chunk in the same file whose lines overlap a ground-truth range. The eval indexes every repo at its pinned commit in a separate folder (`~/.repolens/eval`), so your normal index is untouched. Results are saved to `eval/results/` as markdown + JSON (every question's top hits, for debugging misses).

### Results

140 questions, 7 repos, k = 8. Embedding model `all-MiniLM-L6-v2`, reranker `ms-marco-MiniLM-L-6-v2`, run on a GitHub Actions runner by the `Eval (real models)` workflow. Latency is retrieval only, on that runner's CPU; the reranker rows vary between about 2 and 3.5 seconds from run to run, the quality numbers were identical across runs.

| Config | Recall@1 | Recall@8 | MRR | p50 ms |
| --- | --- | --- | --- | --- |
| A. Fixed-size chunks + vector (baseline) | 33% | 78% | 0.481 | 10 |
| B. AST chunks + vector | 31% | 74% | 0.455 | 11 |
| B2. AST chunks + BM25 only | 51% | 85% | 0.630 | 1 |
| C0. AST chunks + hybrid (RRF) | 46% | 84% | 0.597 | 13 |
| C. AST chunks + hybrid + rerank | 44% | 82% | 0.563 | ~2000 |
| D. C + call graph | 56% | 84% | 0.650 | ~2200 |
| **L. BM25 + call graph, no ML models** | **62%** | **87%** | **0.703** | **2** |

Recall@8 by question type:

| Config | location (56) | understanding (49) | relationship (35) |
| --- | --- | --- | --- |
| A | 75% | 80% | 80% |
| B | 70% | 84% | 66% |
| B2 | 84% | 92% | 77% |
| C0 | 86% | 86% | 80% |
| C | 79% | 84% | 86% |
| D | 80% | 84% | 91% |
| L | 84% | 90% | 89% |

**What the benchmark showed**

The plan was the standard RAG recipe: embeddings, hybrid search, a reranker. The numbers said otherwise.

- **Keyword search beat vector search by a wide margin** (Recall@1 51% vs 31%). Code is full of exact names, and BM25 with a code-aware tokenizer matches them directly.
- **Adding vectors to BM25 didn't help** (C0 84% vs B2 85%), and **the reranker made things worse and 150x slower** (C vs C0: Recall@1 46% to 44%, 13 ms to 2 s).
- **The call graph was the one change that helped everywhere.** On relationship questions it lifts Recall@8 to about 90% whether it's added to the neural pipeline (C 86% to D 91%) or to plain BM25 (B2 77% to L 89%).
- **So the simplest config is the default**: BM25 + call graph (L) has the best Recall@1, Recall@8 and MRR, needs no model, and answers in 2 ms.

**Why, and what this doesn't prove**

- The two models are general-purpose (sentence similarity, web search), not trained on code. A code-specific embedding model or reranker might change the picture; that's untested here.
- The questions were written by reading the code, so their wording shares more vocabulary with the source than real users' questions would. That favors BM25. Two thirds of the questions avoid naming the function they're about, which limits the effect but doesn't remove it.
- A hit means "a retrieved chunk overlaps the ground-truth lines". Fixed-size chunks are bigger, so they overlap more easily. That is part of why A edges out B, and it means A vs B is not a clean comparison of chunking quality.

The two keyword rows (B2, L) use no model, so they are exactly reproducible: CI re-runs them on every push and fails if Recall@8 drops below 82%.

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
  llm.py         LLM providers: Ollama + OpenAI-compatible (chat, streaming, tool calling)
  agent.py       tool-calling agent loop + its tools
  evaluate.py    eval runner + report
  server.py      FastAPI: background indexing queue, search, streaming ask + agent, rate limits
  ratelimit.py   sliding-window rate limiter
  cli.py         commands
eval/
  questions.jsonl          140 questions, 7 repos (python, js, ts)
  validate_questions.py    ground-truth checker
tests/
web/                       Next.js UI (src/components, src/lib)
deploy/starter_repos.txt   repos baked into the demo image
Dockerfile, render.yaml    one-container public demo (see DEPLOY.md)
.github/workflows/         CI + real-model eval
```

## Roadmap

- [x] Week 1: skeleton — clone, AST chunking, vector search, Ollama answers
- [x] Week 2: BM25 + RRF + reranker, 100-question eval set, configs A/B/C, agent mode
- [x] Week 3: call graph + 1-hop expansion, JS/TS support, config D
- [x] Week 4: FastAPI + Next.js UI
- [x] Week 5: cloud LLM providers, incremental indexing, rate limits, CI evals, lite mode + Docker deploy
- [x] Week 6: launch README, public demo on Render
