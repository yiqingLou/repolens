# RepoLens

Ask questions about any GitHub repo in plain English. Answers cite exact files and line numbers.

> Status: **Week 2 — hybrid retrieval, eval set, agent mode.** CLI only, Python repos only. Call graph, JS/TS, and the web UI come next.

## How it works

```
index:  repo URL -> git clone -> tree-sitter chunks (one per function / method / class)
                 -> embeddings -> local Qdrant
                 -> BM25 keyword index over the same chunks

ask:    question -> vector top 30 + BM25 top 30 -> Reciprocal Rank Fusion
                 -> cross-encoder rerank -> top 8 -> Ollama answers with [file:line] citations

agent:  question -> LLM calls tools in a loop (search_code, read_file, grep, find_references, list_files)
                 -> answers once it has evidence, with [file:line] citations
```

### Retrieval modes (`--mode`)

| Mode | What it does |
| --- | --- |
| `vector` | embeddings only (week 1) |
| `bm25` | keyword only; code-aware tokenizer splits `resolve_redirects` / `resolveRedirects` into words and stems them |
| `hybrid` | vector + BM25, merged with Reciprocal Rank Fusion |
| `hybrid-rerank` (default) | hybrid, then a cross-encoder re-scores the fused top 30 |

### Chunking (`--strategy`)

| Strategy | What it does |
| --- | --- |
| `ast` (default) | tree-sitter splits code by function / method / class header; decorators and docstrings kept; long functions split into windows that repeat the signature |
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
| `list_files(prefix)` | what files exist |

Guard rails: max 6 tool rounds then a forced answer, repeated calls are blocked, tool output is capped so a 7B model's context doesn't overflow, and tool errors go back to the model as text instead of crashing.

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
```

Indexes built in week 1 have no BM25 index: re-run `index` once.

Options:

- `--include-tests` on `index`: test files are skipped by default (they crowd out real source)
- `--ref <sha>` on `index`: pin to a commit
- `--embed-model hashing`: offline toy embedder, no download; only for tests/CI
- `--top-k N` on `search` / `ask`, `--max-steps N` on `agent`

Environment variables (see `repolens/config.py`): `REPOLENS_DATA_DIR`, `REPOLENS_EMBED_MODEL`, `REPOLENS_RERANK_MODEL` (`none` to skip reranking, or `BAAI/bge-reranker-base` for a stronger one), `REPOLENS_OLLAMA_URL`, `REPOLENS_OLLAMA_MODEL`, `REPOLENS_OLLAMA_NUM_CTX`.

## Evaluation

`eval/questions.jsonl` holds **100 hand-checked questions over 5 Python repos** (requests, flask, click, httpx, fastapi), 20 each, every one pinned to a commit with ground-truth file + line ranges.

- Types: 40 location ("where is X done"), 35 understanding ("how does X work"), 25 relationship ("who calls X")
- 66 are paraphrased: they describe the code in plain words without naming the function, which is the hard case for keyword search
- `python eval/validate_questions.py eval/questions.jsonl --repos-dir ~/.repolens/eval/repos` re-checks every range against the source

```bash
python -m repolens eval                                      # retrieval, all configs (~10-20 min first run)
python -m repolens eval --configs C --limit 10               # quick check
python -m repolens eval --configs C --with-answers --with-agent   # ask vs agent answer quality (slow, needs Ollama)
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

| Method | Answer hit | Cite prec. | Avg tool calls |
| --- | --- | --- | --- |
| ask on config C | | | 1 retrieval |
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
  chunker.py     ast + fixed chunkers
  embedder.py    sentence-transformers + offline hashing fallback
  store.py       local Qdrant wrapper
  bm25.py        code-aware tokenizer + BM25 index
  reranker.py    cross-encoder reranker
  indexer.py     index side: chunk -> embed -> vectors + BM25
  retriever.py   query side: vector / bm25 / hybrid (RRF) / hybrid-rerank
  llm.py         Ollama chat (with tool calling)
  agent.py       tool-calling agent loop + its tools
  evaluate.py    eval runner + report
  cli.py         commands
eval/
  questions.jsonl          100 questions, 5 repos
  validate_questions.py    ground-truth checker
tests/
```

## Roadmap

- [x] Week 1: skeleton — clone, AST chunking, vector search, Ollama answers
- [x] Week 2: BM25 + RRF + reranker, 100-question eval set, configs A/B/C, agent mode
- [ ] Week 3: call graph + 1-hop expansion, JS/TS support, config D
- [ ] Week 4: FastAPI + Next.js UI
- [ ] Week 5: incremental indexing, rate limits, CI evals, deploy
- [ ] Week 6: launch
