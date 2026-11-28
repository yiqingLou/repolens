"""Re-indexing should only run the embedding model on code that actually changed."""

import pytest

from repolens import bm25, config, graph, store
from repolens.embedder import HashingEmbedder
from repolens.indexer import index_repo
from repolens.retriever import retrieve

VERSION_1 = '''import os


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


def old_helper():
    return "going away"
'''

# vs version 1: two comment lines added on top (every function moves down), parse_settings changed,
# old_helper deleted, save_config added. load_config's text is identical, only its line numbers moved.
VERSION_2 = '''# settings helpers
# (new header comment)
import os


def load_config(path):
    """Read settings from a file."""
    with open(path) as f:
        return parse_settings(f.read())


def parse_settings(text):
    settings = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        key, _, value = line.partition("=")
        settings[key.strip()] = value.strip()
    return settings


def save_config(path, settings):
    with open(path, "w") as f:
        f.write(str(settings))
'''


class CountingEmbedder(HashingEmbedder):
    """the offline embedder, but it remembers how many texts it was asked to embed"""

    def __init__(self):
        super().__init__()
        self.embedded_texts = []

    def embed(self, texts, batch_size=32, on_progress=None):
        self.embedded_texts.extend(texts)
        return super().embed(texts, batch_size=batch_size, on_progress=on_progress)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    original_dir = config.DATA_DIR
    config.use_data_dir(tmp_path)
    monkeypatch.setattr(config, "RERANK_MODEL", "none")
    state = {"source": VERSION_1, "commit": "commit-1"}

    def fake_clone(url, ref=None):
        repo_dir = config.repos_dir() / "acme" / "demo"
        (repo_dir / "pkg").mkdir(parents=True, exist_ok=True)
        (repo_dir / "pkg" / "core.py").write_text(state["source"])
        return repo_dir, state["commit"]

    embedder = CountingEmbedder()
    monkeypatch.setattr("repolens.indexer.clone_or_pull", fake_clone)
    monkeypatch.setattr("repolens.indexer.get_embedder", lambda model_name=None: embedder)
    monkeypatch.setattr("repolens.retriever.get_embedder", lambda model_name=None: embedder)

    yield state, embedder

    bm25.forget("acme__demo__ast")
    graph.forget("acme__demo__ast")
    config.use_data_dir(original_dir)


def test_first_index_embeds_everything(repo):
    state, embedder = repo
    info = index_repo("acme/demo")
    assert info["incremental"] is False
    assert info["chunks_embedded"] == info["chunks"] == len(embedder.embedded_texts) == 4
    assert info["chunks_reused"] == 0


def test_reindex_without_changes_embeds_nothing(repo):
    state, embedder = repo
    index_repo("acme/demo")
    embedder.embedded_texts.clear()

    info = index_repo("acme/demo")
    assert info["incremental"] is True
    assert embedder.embedded_texts == []
    assert info["chunks_reused"] == 4 and info["chunks_embedded"] == 0 and info["chunks_removed"] == 0


def test_reindex_only_embeds_changed_code(repo):
    state, embedder = repo
    index_repo("acme/demo")
    embedder.embedded_texts.clear()

    state["source"], state["commit"] = VERSION_2, "commit-2"
    info = index_repo("acme/demo")

    embedded = "\n".join(embedder.embedded_texts)
    assert "def parse_settings" in embedded          # changed
    assert "def save_config" in embedded             # new
    assert "def load_config" not in embedded         # same text, it only moved down -> vector reused
    assert info["commit"] == "commit-2"
    assert info["chunks_embedded"] == 3              # module header + parse_settings + save_config
    assert info["chunks_reused"] == 1                # load_config
    assert info["chunks_removed"] >= 1               # old_helper (and the old positions)

    # the reused chunk is findable at its NEW line numbers
    top = retrieve("acme/demo", "load_config read settings file", mode="vector", top_k=1)[0]
    assert top["symbol"] == "load_config" and top["start_line"] == 6

    # the deleted function is gone from every index
    assert store.collection_dim("acme__demo__ast") == embedder.dim
    all_symbols = {hit["symbol"] for hit in retrieve("acme/demo", "helper going away config", mode="hybrid", top_k=20)}
    assert "old_helper" not in all_symbols and "save_config" in all_symbols
    assert graph.load("acme__demo__ast").find("old_helper") == []
    assert len(store.stored_hashes("acme__demo__ast")) == info["chunks"] == 4


def test_full_flag_rebuilds_from_scratch(repo):
    state, embedder = repo
    index_repo("acme/demo")
    embedder.embedded_texts.clear()
    info = index_repo("acme/demo", full=True)
    assert info["incremental"] is False and len(embedder.embedded_texts) == 4
