"""Glue: clone -> chunk -> embed -> store. Also the query side: embed question -> search."""

import json
import time

from repolens import config, store
from repolens.chunker import SUPPORTED_EXTENSIONS, chunk_file
from repolens.embedder import get_embedder
from repolens.repo import clone_or_pull, iter_source_files, parse_repo_url, repo_id

MANIFEST_PATH = config.DATA_DIR / "manifest.json"


def _load_manifest():
    if not MANIFEST_PATH.exists():
        return {}
    return json.loads(MANIFEST_PATH.read_text())


def _save_manifest(manifest):
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))


def index_repo(url, strategy="ast", embed_model=None, include_tests=False):
    started_at = time.time()
    owner, name = parse_repo_url(url)
    repo_key = repo_id(owner, name)

    local_path, commit_sha = clone_or_pull(url)

    # 1) chunk every supported file
    all_chunks = []
    file_count = 0
    source_files = iter_source_files(local_path, set(SUPPORTED_EXTENSIONS), include_tests=include_tests)
    for absolute_path, relative_path in source_files:
        source_text = absolute_path.read_text(encoding="utf-8", errors="replace")
        file_chunks = chunk_file(source_text, relative_path, strategy=strategy)
        all_chunks.extend(file_chunks)
        file_count += 1

    # md5 ids can collide if the same symbol shows up twice at the same lines (rare) -> dedupe
    unique_chunks = list({chunk.chunk_id: chunk for chunk in all_chunks}.values())
    print(f"[index] {file_count} files -> {len(unique_chunks)} chunks ({strategy})")
    if not unique_chunks:
        raise RuntimeError("no supported source files found (week 1 only handles .py)")

    # 2) embed
    embedder = get_embedder(embed_model)
    texts_to_embed = [chunk.embedding_text() for chunk in unique_chunks]
    vectors = embedder.embed(texts_to_embed)

    # 3) store
    collection = store.collection_name(repo_key, strategy)
    store.recreate_collection(collection, embedder.dim)
    store.upsert_chunks(collection, unique_chunks, vectors)

    elapsed_seconds = round(time.time() - started_at, 1)
    manifest = _load_manifest()
    manifest[collection] = {
        "repo": f"{owner}/{name}",
        "strategy": strategy,
        "embed_model": embedder.name,
        "commit": commit_sha,
        "files": file_count,
        "chunks": len(unique_chunks),
        "index_seconds": elapsed_seconds,
    }
    _save_manifest(manifest)
    print(f"[index] done in {elapsed_seconds}s -> collection {collection}")
    return manifest[collection]


def retrieve(url, question, strategy="ast", top_k=config.TOP_K):
    owner, name = parse_repo_url(url)
    collection = store.collection_name(repo_id(owner, name), strategy)
    manifest = _load_manifest()
    if collection not in manifest:
        raise RuntimeError(f"{owner}/{name} isn't indexed with strategy '{strategy}' yet. run `index` first")

    # must use the same embedder the index was built with, or the vectors mean nothing
    embedder = get_embedder(manifest[collection]["embed_model"])
    query_vector = embedder.embed([question])[0]
    hits = store.search(collection, query_vector, top_k=top_k)

    # attach a github link so citations are clickable
    commit_sha = manifest[collection]["commit"]
    for hit in hits:
        hit["url"] = (
            f"https://github.com/{owner}/{name}/blob/{commit_sha}/{hit['file_path']}"
            f"#L{hit['start_line']}-L{hit['end_line']}"
        )
    return hits
