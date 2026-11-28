"""Glue for the index side: clone -> chunk -> embed -> store vectors + BM25."""

import json
import time

from repolens import bm25, config, graph, store
from repolens.chunker import SUPPORTED_EXTENSIONS, chunk_file
from repolens.embedder import get_embedder
from repolens.repo import clone_or_pull, iter_source_files, parse_repo_url, repo_id


def load_manifest():
    path = config.manifest_path()
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def _save_manifest(manifest):
    path = config.manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2))


def index_repo(url, strategy="ast", embed_model=None, include_tests=False, ref=None):
    started_at = time.time()
    owner, name = parse_repo_url(url)
    repo_key = repo_id(owner, name)

    local_path, commit_sha = clone_or_pull(url, ref=ref)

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
        raise RuntimeError("no supported source files found (Python, JavaScript and TypeScript only)")

    # 2) embed
    embed_started_at = time.time()
    embedder = get_embedder(embed_model)
    texts_to_embed = [chunk.embedding_text() for chunk in unique_chunks]
    vectors = embedder.embed(texts_to_embed)
    embed_seconds = time.time() - embed_started_at

    # 3) store vectors
    collection = store.collection_name(repo_key, strategy)
    store.recreate_collection(collection, embedder.dim)
    store.upsert_chunks(collection, unique_chunks, vectors)

    # 4) keyword index over the exact same chunks
    payloads = [store.chunk_payload(chunk) for chunk in unique_chunks]
    bm25.build_and_save(collection, payloads)
    bm25.forget(collection)

    # 5) call graph (needs real functions, so only for the ast strategy)
    graph_nodes, graph_edges = 0, 0
    if strategy == "ast":
        graph.forget(collection)
        graph_nodes, graph_edges = graph.build(collection, unique_chunks)
        print(f"[index] call graph: {graph_nodes} functions, {graph_edges} call edges")

    elapsed_seconds = round(time.time() - started_at, 1)
    manifest = load_manifest()
    manifest[collection] = {
        "repo": f"{owner}/{name}",
        "strategy": strategy,
        "embed_model": embedder.name,
        "commit": commit_sha,
        "files": file_count,
        "chunks": len(unique_chunks),
        "index_seconds": elapsed_seconds,
        "embed_seconds": round(embed_seconds, 1),
        "graph_nodes": graph_nodes,
        "graph_edges": graph_edges,
    }
    _save_manifest(manifest)
    print(f"[index] done in {elapsed_seconds}s -> collection {collection}")
    return manifest[collection]
