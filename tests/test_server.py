import json
import subprocess
import time

import pytest
from fastapi.testclient import TestClient

from repolens import bm25, config, graph, server

DEMO_SOURCE = '''import os


def load_config(path):
    """Read settings from a file."""
    with open(path) as f:
        return parse_settings(f.read())


def parse_settings(text):
    settings = {}
    for line in text.splitlines():
        key, _, value = line.partition("=")
        settings[key.strip()] = value.strip()
    return settings


class App:
    def start(self):
        return load_config(os.environ.get("APP_CONFIG", "app.cfg"))
'''


@pytest.fixture
def client(tmp_path, monkeypatch):
    """API client with: its own data folder, the offline embedder, no reranker, and a fake `git clone`"""
    original_dir = config.DATA_DIR
    config.use_data_dir(tmp_path)
    monkeypatch.setattr(config, "EMBED_MODEL", "hashing")
    monkeypatch.setattr(config, "RERANK_MODEL", "none")

    def fake_clone(url, ref=None):
        if "missing" in url:
            raise subprocess.CalledProcessError(128, ["git", "clone"])
        owner, name = url.split("/")[-2:]
        repo_dir = config.repos_dir() / owner / name
        (repo_dir / "pkg").mkdir(parents=True, exist_ok=True)
        (repo_dir / "pkg" / "core.py").write_text(DEMO_SOURCE)
        return repo_dir, "abc1234def"

    monkeypatch.setattr("repolens.indexer.clone_or_pull", fake_clone)
    server.jobs.clear()

    yield TestClient(server.app)

    server.index_queue.join()
    server.jobs.clear()
    bm25.forget("acme__demo__ast")
    graph.forget("acme__demo__ast")
    config.use_data_dir(original_dir)


def wait_until_indexed(client, repo="acme/demo", timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        entries = {entry["repo"]: entry for entry in client.get("/api/repos").json()["repos"]}
        if repo in entries and entries[repo]["status"] in ("ready", "error"):
            return entries[repo]
        time.sleep(0.05)
    raise AssertionError(f"{repo} never finished indexing")


def read_events(response):
    """parse an SSE body into [(event, data), ...]"""
    events = []
    for block in response.text.strip().split("\n\n"):
        lines = block.split("\n")
        event_name = lines[0].removeprefix("event: ")
        data = json.loads(lines[1].removeprefix("data: "))
        events.append((event_name, data))
    return events


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert set(body["llm"]) == {"provider", "local", "reachable", "model", "model_installed"}


def test_add_repo_indexes_in_background(client):
    assert client.get("/api/repos").json() == {"repos": []}

    response = client.post("/api/repos", json={"repo": "https://github.com/acme/demo"})
    assert response.status_code == 202
    assert response.json() == {"repo": "acme/demo", "status": "queued"}

    entry = wait_until_indexed(client)
    assert entry["status"] == "ready"
    assert entry["commit"] == "abc1234def"
    assert entry["files"] == 1 and entry["chunks"] >= 4
    assert entry["functions"] == 3 and entry["call_edges"] == 2
    assert entry["languages"] == ["python"]


def test_bad_and_unknown_repos(client):
    assert client.post("/api/repos", json={"repo": "../etc"}).status_code == 400
    assert client.post("/api/repos", json={"repo": "not a repo"}).status_code == 400
    response = client.post("/api/search", json={"repo": "acme/demo", "question": "config"})
    assert response.status_code == 404
    assert "isn't indexed yet" in response.json()["detail"]


def test_failed_clone_shows_a_useful_error(client):
    client.post("/api/repos", json={"repo": "acme/missing"})
    entry = wait_until_indexed(client, "acme/missing")
    assert entry["status"] == "error"
    assert "Couldn't download this repo" in entry["error"]


def test_search(client):
    client.post("/api/repos", json={"repo": "acme/demo"})
    wait_until_indexed(client)

    body = client.post("/api/search", json={"repo": "acme/demo", "question": "who calls load_config?"}).json()
    assert body["commit"] == "abc1234def"
    top = body["hits"][0]
    assert top["symbol"] == "App.start"   # routed through the call graph
    assert top["url"] == "https://github.com/acme/demo/blob/abc1234def/pkg/core.py#L19-L20"
    assert "embedding_text" not in top

    too_long = client.post("/api/search", json={"repo": "acme/demo", "question": "x" * 501})
    assert too_long.status_code == 422


def test_ask_streams_sources_then_tokens(client, monkeypatch):
    client.post("/api/repos", json={"repo": "acme/demo"})
    wait_until_indexed(client)

    def fake_stream(messages, model=None, timeout=300):
        assert "Code snippets:" in messages[1]["content"]
        yield "It reads the file "
        yield "[pkg/core.py:4-7]."

    monkeypatch.setattr("repolens.llm.chat_stream", fake_stream)
    response = client.post("/api/ask", json={"repo": "acme/demo", "question": "where is config loaded?"})
    assert response.headers["content-type"].startswith("text/event-stream")

    events = read_events(response)
    assert [name for name, _ in events] == ["meta", "sources", "token", "token", "done"]
    assert events[0][1]["commit"] == "abc1234def"
    assert any(hit["symbol"] == "load_config" for hit in events[1][1]["hits"])
    assert "".join(data["text"] for name, data in events if name == "token") == "It reads the file [pkg/core.py:4-7]."


def test_ask_reports_llm_errors_in_the_stream(client, monkeypatch):
    client.post("/api/repos", json={"repo": "acme/demo"})
    wait_until_indexed(client)

    def broken_stream(messages, model=None, timeout=300):
        raise RuntimeError("can't reach Ollama at http://localhost:11434")
        yield  # pragma: no cover  (makes this a generator)

    monkeypatch.setattr("repolens.llm.chat_stream", broken_stream)
    events = read_events(client.post("/api/ask", json={"repo": "acme/demo", "question": "config?"}))
    # sources still arrive, so the page can show the code even without an LLM
    assert [name for name, _ in events] == ["meta", "sources", "error"]
    assert "can't reach Ollama" in events[2][1]["message"]


def test_agent_streams_steps_then_answer(client, monkeypatch):
    client.post("/api/repos", json={"repo": "acme/demo"})
    wait_until_indexed(client)

    script = [
        {"content": "", "tool_calls": [{"function": {"name": "call_graph",
                                                     "arguments": {"symbol": "load_config",
                                                                   "direction": "callers"}}}]},
        {"content": "App.start calls it [pkg/core.py:19-20]."},
    ]
    calls = []

    def fake_chat(messages, tools=None, model=None, timeout=300):
        calls.append(1)
        return script[len(calls) - 1]

    monkeypatch.setattr("repolens.llm.chat", fake_chat)
    events = read_events(client.post("/api/agent", json={"repo": "acme/demo", "question": "who loads config?"}))
    assert [name for name, _ in events] == ["meta", "step", "answer", "done"]
    assert events[1][1]["tool"] == "call_graph"
    assert "App.start" in events[1][1]["result_preview"]
    assert events[2][1]["text"] == "App.start calls it [pkg/core.py:19-20]."
    assert events[3][1]["tool_calls"] == 1


def test_old_format_index_gives_a_helpful_error(client):
    client.post("/api/repos", json={"repo": "acme/demo"})
    wait_until_indexed(client)

    # pretend the index came from week 1: no keyword index on disk
    (config.bm25_dir() / "acme__demo__ast.pkl").unlink()
    bm25.forget("acme__demo__ast")

    response = client.post("/api/ask", json={"repo": "acme/demo", "question": "where is config loaded?"})
    assert response.status_code == 409
    assert "older version" in response.json()["detail"]
