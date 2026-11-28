"""Lite mode (REPOLENS_EMBED_MODEL=none): keyword + call graph search with no ML model and no vector store."""

import pytest

from repolens import bm25, config, graph
from repolens.indexer import index_repo
from repolens.retriever import retrieve

SOURCE = '''def resolve_proxies(request):
    return should_bypass(request)


def should_bypass(request):
    return False


class Session:
    def send(self, request):
        return resolve_proxies(request)
'''


@pytest.fixture
def lite_repo(tmp_path, monkeypatch):
    original_dir = config.DATA_DIR
    config.use_data_dir(tmp_path)
    monkeypatch.setattr(config, "EMBED_MODEL", "none")
    monkeypatch.setattr(config, "RERANK_MODEL", "none")

    def fake_clone(url, ref=None):
        repo_dir = config.repos_dir() / "acme" / "demo"
        repo_dir.mkdir(parents=True, exist_ok=True)
        (repo_dir / "net.py").write_text(SOURCE)
        return repo_dir, "abc123"

    monkeypatch.setattr("repolens.indexer.clone_or_pull", fake_clone)
    # if anything tried to load an embedding model in lite mode, fail the test
    monkeypatch.setattr("repolens.indexer.get_embedder", lambda *a, **k: pytest.fail("lite mode loaded an embedder"))

    info = index_repo("acme/demo")
    yield info
    bm25.forget("acme__demo__ast")
    graph.forget("acme__demo__ast")
    config.use_data_dir(original_dir)


def test_lite_index_has_no_vector_store(lite_repo):
    assert lite_repo["embed_model"] == "none"
    assert lite_repo["chunks"] == 4 and lite_repo["graph_edges"] == 2   # send->resolve_proxies->should_bypass
    assert not config.qdrant_dir().exists()                             # qdrant was never touched
    assert config.bm25_dir().exists() and config.graph_dir().exists()


def test_default_mode_falls_back_to_keywords_plus_graph(lite_repo):
    hits = retrieve("acme/demo", "Which functions call resolve_proxies?")   # default mode is "graph"
    assert hits[0]["symbol"] == "Session.send"                              # answered from the call graph
    assert hits[0]["url"].endswith("/blob/abc123/net.py#L10-L11")

    for mode in ("bm25", "hybrid", "hybrid-rerank", "keyword-graph"):
        symbols = [hit["symbol"] for hit in retrieve("acme/demo", "should bypass proxies", mode=mode)]
        assert "should_bypass" in symbols and "resolve_proxies" in symbols


def test_vector_mode_explains_itself(lite_repo):
    with pytest.raises(RuntimeError, match="lite mode"):
        retrieve("acme/demo", "anything", mode="vector")
