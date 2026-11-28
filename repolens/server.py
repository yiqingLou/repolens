"""Web API (FastAPI). Start it with:  python -m repolens serve

  GET  /api/health                 is the server up, is Ollama reachable
  GET  /api/repos                  indexed repos + ones being indexed (with progress)
  POST /api/repos   {repo}         start indexing a repo in the background
  POST /api/search  {repo, question, mode?, top_k?}   retrieval only, plain JSON
  POST /api/ask     {repo, question, mode?}           streamed answer (Server-Sent Events)
  POST /api/agent   {repo, question}                  streamed agent run (Server-Sent Events)

streaming format (SSE): each message is "event: <name>\\ndata: <json>\\n\\n"
  ask:    meta -> sources -> token, token, ... -> done        (or error)
  agent:  meta -> step, step, ... -> answer -> done           (or error)

how indexing works here: POST /api/repos just puts the repo in a queue and returns right away.
ONE background thread takes repos off the queue and indexes them one at a time. the page polls
GET /api/repos to show progress. one worker on purpose: embedding is CPU-heavy, two at once
would just make both slow.
"""

import json
import queue
import threading
import time
from pathlib import Path
from typing import Literal

import requests
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from repolens import __version__, config, llm, store
from repolens.indexer import index_repo, load_manifest
from repolens.ratelimit import SlidingWindowLimiter
from repolens.repo import parse_repo_url, repo_id
from repolens.retriever import retrieve

app = FastAPI(title="RepoLens API", version=__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in config.CORS_ORIGINS if origin.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------- request bodies

class AddRepoRequest(BaseModel):
    repo: str = Field(min_length=3, max_length=200, description="owner/name or a github url")


class SearchRequest(BaseModel):
    repo: str = Field(min_length=3, max_length=200)
    question: str = Field(min_length=1, max_length=config.MAX_QUESTION_CHARS)
    mode: Literal["vector", "bm25", "hybrid", "hybrid-rerank", "graph", "keyword-graph"] = config.DEFAULT_MODE
    top_k: int = Field(default=config.TOP_K, ge=1, le=20)


class AskRequest(BaseModel):
    repo: str = Field(min_length=3, max_length=200)
    question: str = Field(min_length=1, max_length=config.MAX_QUESTION_CHARS)
    mode: Literal["vector", "bm25", "hybrid", "hybrid-rerank", "graph", "keyword-graph"] = config.DEFAULT_MODE


class AgentRequest(BaseModel):
    repo: str = Field(min_length=3, max_length=200)
    question: str = Field(min_length=1, max_length=config.MAX_QUESTION_CHARS)


# ---------------------------------------------------------------- rate limits

limiter = SlidingWindowLimiter()
MINUTE = 60
DAY = 24 * 60 * 60


def client_ip(request: Request):
    if config.TRUST_PROXY:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()  # first entry = the original visitor
    return request.client.host if request.client else "unknown"


def _enforce(key, limit, window_seconds, message, cost=1):
    allowed, retry_after = limiter.check(key, limit, window_seconds, cost=cost)
    if not allowed:
        raise HTTPException(status_code=429, detail=message, headers={"Retry-After": str(retry_after)})


def limit_llm(request: Request, cost=1):
    """for ask + agent: per-visitor limits first, then the shared daily budget"""
    if not config.RATE_LIMIT_ENABLED:
        return
    ip = client_ip(request)
    _enforce(f"ask-minute:{ip}", config.ASK_PER_MINUTE, MINUTE,
             "You're asking faster than this demo allows. Wait a minute and try again.")
    _enforce(f"ask-day:{ip}", config.ASK_PER_DAY, DAY,
             "You've reached today's question limit for this demo. Run RepoLens locally for unlimited use.")
    _enforce("llm-day:everyone", config.LLM_CALLS_PER_DAY, DAY,
             "This demo has used up its free model quota for today. Search still works, or run RepoLens locally.",
             cost=cost)


def limit_ask(request: Request):
    limit_llm(request, cost=1)


def limit_agent(request: Request):
    if not config.ALLOW_AGENT:
        raise HTTPException(status_code=403, detail="Agent mode is turned off on this server.")
    limit_llm(request, cost=config.AGENT_COST)


def limit_search(request: Request):
    if config.RATE_LIMIT_ENABLED:
        _enforce(f"search-minute:{client_ip(request)}", config.SEARCH_PER_MINUTE, MINUTE,
                 "Too many searches at once. Wait a minute and try again.")


def limit_add_repo(request: Request):
    if not config.ALLOW_ADD_REPOS:
        raise HTTPException(status_code=403, detail="Adding repos is turned off on this demo. "
                                                    "Run RepoLens locally to index your own.")
    if config.RATE_LIMIT_ENABLED:
        _enforce(f"add-day:{client_ip(request)}", config.ADD_REPO_PER_DAY, DAY,
                 "You've added the maximum number of repos for today on this demo.")


# ---------------------------------------------------------------- indexing jobs (in memory)

jobs = {}                      # repo key -> {"repo", "status", "stage", "progress", "error"}
jobs_lock = threading.Lock()
index_queue = queue.Queue()
_worker_thread = None

STAGE_LABELS = {
    "cloning": "Downloading from GitHub",
    "chunking": "Splitting code into functions",
    "embedding": "Embedding",
    "saving": "Saving the index",
}


def _set_job(repo_key, **changes):
    with jobs_lock:
        jobs.setdefault(repo_key, {}).update(changes)


def _index_worker():
    while True:
        repo_key, repo_name = index_queue.get()

        def on_progress(stage, done=0, total=0):
            # rough overall progress: embedding is ~80% of the time
            if stage == "cloning":
                fraction = 0.03
            elif stage == "chunking":
                fraction = 0.10
            elif stage == "embedding":
                fraction = 0.10 + 0.82 * (done / total if total else 0)
            else:
                fraction = 0.95
            label = STAGE_LABELS.get(stage, stage)
            if stage == "embedding" and total:
                label = f"Embedding {done} of {total} code chunks"
            _set_job(repo_key, status="indexing", stage=label, progress=round(fraction, 3))

        try:
            _set_job(repo_key, status="indexing", stage=STAGE_LABELS["cloning"], progress=0.0, error=None)
            index_repo(repo_name, strategy="ast", on_progress=on_progress, max_files=config.MAX_INDEX_FILES)
            with jobs_lock:
                jobs.pop(repo_key, None)  # done -> it now shows up from the manifest as "ready"
        except Exception as error:  # clone failed, repo doesn't exist, no supported files...
            message = str(error)
            if "returned non-zero exit status" in message:
                message = "Couldn't download this repo from GitHub. Check the name, and that it's public."
            _set_job(repo_key, status="error", stage="", progress=0.0, error=message)
        finally:
            index_queue.task_done()


def _ensure_worker():
    global _worker_thread
    if _worker_thread is None or not _worker_thread.is_alive():
        _worker_thread = threading.Thread(target=_index_worker, name="repolens-indexer", daemon=True)
        _worker_thread.start()


# ---------------------------------------------------------------- helpers

def _parse_repo(repo_text):
    try:
        return parse_repo_url(repo_text)
    except ValueError:
        raise HTTPException(status_code=400, detail="That doesn't look like a GitHub repo. Use owner/name, "
                                                    "like psf/requests.")


def _indexed_info(owner, name):
    collection = store.collection_name(repo_id(owner, name), "ast")
    return load_manifest().get(collection)


def _require_indexed(repo_text):
    owner, name = _parse_repo(repo_text)
    info = _indexed_info(owner, name)
    if info is None:
        raise HTTPException(status_code=404, detail=f"{owner}/{name} isn't indexed yet. Add it first.")
    return owner, name, info


def _retrieve_or_409(repo_name, question, **options):
    """retrieve(), but an index problem becomes a readable 409 instead of a 500.
        the usual cause: the repo was indexed by an older version that had no keyword index yet"""
    try:
        return retrieve(repo_name, question, **options)
    except RuntimeError as error:
        message = str(error)
        if "re-run `index`" in message:
            message = (f"{repo_name} was indexed by an older version of RepoLens. "
                       "Update its index (\"Check GitHub for new commits\"), then ask again.")
        raise HTTPException(status_code=409, detail=message)


def _public_hit(hit):
    """what the browser gets for one search hit (no need to ship the embedding text)"""
    return {
        "file_path": hit["file_path"],
        "start_line": hit["start_line"],
        "end_line": hit["end_line"],
        "symbol": hit.get("symbol", ""),
        "kind": hit.get("kind", ""),
        "score": round(float(hit.get("score", 0.0)), 4),
        "url": hit.get("url", ""),
        "code": hit["code"],
    }


def _sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}  # tell proxies not to buffer the stream


# ---------------------------------------------------------------- routes

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "version": __version__,
        "llm": llm.status(),
        "features": {
            "add_repos": config.ALLOW_ADD_REPOS,
            "agent": config.ALLOW_AGENT,
            "search": "lite" if config.EMBED_MODEL == "none" else "full",
        },
    }


@app.get("/api/repos")
def list_repos():
    repos = {}
    for collection, info in load_manifest().items():
        if info.get("strategy") != "ast":
            continue
        owner, name = parse_repo_url(info["repo"])
        repos[repo_id(owner, name)] = {
            "repo": info["repo"],
            "status": "ready",
            "stage": "",
            "progress": 1.0,
            "error": None,
            "commit": info["commit"],
            "files": info["files"],
            "chunks": info["chunks"],
            "functions": info.get("graph_nodes", 0),
            "call_edges": info.get("graph_edges", 0),
            "languages": info.get("languages", []),
        }

    with jobs_lock:
        for repo_key, job in jobs.items():
            entry = repos.get(repo_key, {
                "repo": job["repo"], "commit": None, "files": 0, "chunks": 0,
                "functions": 0, "call_edges": 0, "languages": [],
            })
            entry.update({
                "status": job.get("status", "queued"),
                "stage": job.get("stage", ""),
                "progress": job.get("progress", 0.0),
                "error": job.get("error"),
            })
            repos[repo_key] = entry

    return {"repos": sorted(repos.values(), key=lambda entry: entry["repo"].lower())}


@app.post("/api/repos", status_code=202, dependencies=[Depends(limit_add_repo)])
def add_repo(body: AddRepoRequest):
    owner, name = _parse_repo(body.repo)
    repo_key = repo_id(owner, name)
    repo_name = f"{owner}/{name}"

    with jobs_lock:
        existing = jobs.get(repo_key)
        if existing and existing.get("status") in ("queued", "indexing"):
            return {"repo": repo_name, "status": existing["status"]}  # already on its way, don't queue twice
        jobs[repo_key] = {"repo": repo_name, "status": "queued", "stage": "Waiting in line", "progress": 0.0,
                          "error": None}

    _ensure_worker()
    index_queue.put((repo_key, repo_name))
    return {"repo": repo_name, "status": "queued"}


@app.post("/api/search", dependencies=[Depends(limit_search)])
def search(body: SearchRequest):
    owner, name, info = _require_indexed(body.repo)
    timings = {}
    hits = _retrieve_or_409(f"{owner}/{name}", body.question, mode=body.mode, top_k=body.top_k, timings=timings)
    return {
        "repo": info["repo"],
        "commit": info["commit"],
        "hits": [_public_hit(hit) for hit in hits],
        "ms": round(timings.get("total_ms", 0.0), 1),
    }


@app.post("/api/ask", dependencies=[Depends(limit_ask)])
def ask(body: AskRequest):
    owner, name, info = _require_indexed(body.repo)
    # retrieval happens BEFORE we start streaming, so a bad request is still a normal HTTP error
    timings = {}
    hits = _retrieve_or_409(f"{owner}/{name}", body.question, mode=body.mode, timings=timings)

    def event_stream():
        started_at = time.perf_counter()
        yield _sse("meta", {"repo": info["repo"], "commit": info["commit"], "mode": body.mode,
                            "retrieval_ms": round(timings.get("total_ms", 0.0), 1)})
        yield _sse("sources", {"hits": [_public_hit(hit) for hit in hits]})
        try:
            for text in llm.chat_stream(llm.ask_messages(body.question, hits)):
                yield _sse("token", {"text": text})
        except RuntimeError as error:
            yield _sse("error", {"message": str(error)})
            return
        except requests.RequestException as error:
            yield _sse("error", {"message": f"The language model stopped responding ({type(error).__name__})."})
            return
        yield _sse("done", {"seconds": round(time.perf_counter() - started_at, 2)})

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/api/agent", dependencies=[Depends(limit_agent)])
def agent(body: AgentRequest):
    from repolens.agent import RepoTools, run_agent

    owner, name, info = _require_indexed(body.repo)
    repo_name = f"{owner}/{name}"
    try:
        RepoTools(repo_name)  # fails fast (as a normal HTTP error) if the checkout or index is missing
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error))

    # the agent runs in its own thread and drops events in a queue; this generator forwards them
    events = queue.Queue()

    def on_step(step):
        events.put(("step", {
            "step": step["step"],
            "tool": step["tool"],
            "arguments": step["arguments"],
            "result_preview": step["result_preview"],
        }))

    def run():
        try:
            result = run_agent(repo_name, body.question, on_step=on_step)
            events.put(("answer", {"text": result["answer"]}))
            events.put(("done", {"seconds": round(result["seconds"], 2), "tool_calls": len(result["steps"])}))
        except RuntimeError as error:
            events.put(("error", {"message": str(error)}))
        except Exception as error:
            events.put(("error", {"message": f"The agent crashed ({type(error).__name__}: {error})."}))
        finally:
            events.put(None)

    def event_stream():
        yield _sse("meta", {"repo": info["repo"], "commit": info["commit"], "mode": "agent"})
        threading.Thread(target=run, name="repolens-agent", daemon=True).start()
        while True:
            item = events.get()
            if item is None:
                break
            event_name, data = item
            yield _sse(event_name, data)

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=SSE_HEADERS)


def mount_web_ui(directory):
    """serve the built website from the same server (must be added AFTER the /api routes,
        because a mount at "/" catches everything that didn't match before it)"""
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=directory, html=True), name="web")


if config.WEB_DIR and Path(config.WEB_DIR).is_dir():
    mount_web_ui(config.WEB_DIR)


def serve(host=None, port=None):
    import uvicorn
    uvicorn.run(app, host=host or config.SERVER_HOST, port=port or config.SERVER_PORT, log_level="info")
