"""Glue for the index side: clone -> chunk -> embed -> store vectors + BM25."""

import json
import time

import numpy as np

from repolens import bm25, config, graph, store
from repolens.chunker import SUPPORTED_EXTENSIONS, chunk_file, language_for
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


def index_repo(url, strategy="ast", embed_model=None, include_tests=False, ref=None,
               write_lock=None, on_progress=None, max_files=None, full=False):
    """full=True throws the old index away; otherwise unchanged chunks keep their vectors (incremental).
        on_progress(stage, done, total): the web server uses it to show a progress bar.
        the final writes happen under store.INDEX_LOCK so a search never sees a half-written index"""
    started_at = time.time()
    owner, name = parse_repo_url(url)
    repo_key = repo_id(owner, name)

    def report(stage, done=0, total=0):
        if on_progress:
            on_progress(stage, done, total)

    report("cloning")
    local_path, commit_sha = clone_or_pull(url, ref=ref)
    report("chunking")

    # 1) chunk every supported file
    all_chunks = []
    file_count = 0
    source_files = iter_source_files(local_path, set(SUPPORTED_EXTENSIONS), include_tests=include_tests)
    for absolute_path, relative_path in source_files:
        source_text = absolute_path.read_text(encoding="utf-8", errors="replace")
        file_chunks = chunk_file(source_text, relative_path, strategy=strategy)
        all_chunks.extend(file_chunks)
        file_count += 1
        if max_files is not None and file_count > max_files:
            raise RuntimeError(f"This repo has more than {max_files} source files, which is too big for this server.")

    # md5 ids can collide if the same symbol shows up twice at the same lines (rare) -> dedupe
    unique_chunks = list({chunk.chunk_id: chunk for chunk in all_chunks}.values())
    print(f"[index] {file_count} files -> {len(unique_chunks)} chunks ({strategy})")
    if not unique_chunks:
        raise RuntimeError("no supported source files found (Python, JavaScript and TypeScript only)")

    # 2) decide what actually needs the embedding model.
    #    embedding is ~90% of indexing time, so on a re-index we reuse every vector whose text didn't change
    lite = (embed_model or config.EMBED_MODEL) == "none"   # lite mode: keyword + call graph only, no vectors
    embedder = None if lite else get_embedder(embed_model)
    embedder_name = "none" if lite else embedder.name
    collection = store.collection_name(repo_key, strategy)
    new_hashes = {chunk.chunk_id: store.content_hash(chunk) for chunk in unique_chunks}

    with store.INDEX_LOCK:
        previous = load_manifest().get(collection)
        can_reuse = (
            not lite
            and not full
            and previous is not None
            and previous.get("embed_model") == embedder.name
            and store.collection_dim(collection) == embedder.dim
        )
        old_hashes = store.stored_hashes(collection) if can_reuse else {}

    old_id_for_hash = {old_hash: chunk_id for chunk_id, old_hash in old_hashes.items() if old_hash}
    untouched_ids = set()        # same id, same text -> leave the stored point alone
    moved = []                   # (chunk, old id): same text under a new id (lines shifted) -> copy the vector
    chunks_to_embed = []         # new or changed text -> needs the model
    for chunk in unique_chunks:
        chunk_hash = new_hashes[chunk.chunk_id]
        if old_hashes.get(chunk.chunk_id) == chunk_hash:
            untouched_ids.add(chunk.chunk_id)
        elif chunk_hash in old_id_for_hash:
            moved.append((chunk, old_id_for_hash[chunk_hash]))
        else:
            chunks_to_embed.append(chunk)
    stale_ids = [chunk_id for chunk_id in old_hashes if chunk_id not in new_hashes]

    if lite:
        chunks_to_embed = []

    embed_started_at = time.time()
    texts_to_embed = [chunk.embedding_text() for chunk in chunks_to_embed]
    if not lite:
        report("embedding", 0, len(texts_to_embed))
    if lite:
        new_vectors = None
    elif texts_to_embed:
        new_vectors = embedder.embed(texts_to_embed,
                                     on_progress=lambda done, total: report("embedding", done, total))
    else:
        new_vectors = np.zeros((0, embedder.dim), dtype=np.float32)
    embed_seconds = time.time() - embed_started_at
    reused_count = len(untouched_ids) + len(moved)
    if can_reuse:
        print(f"[index] incremental: {reused_count} chunks reused, {len(chunks_to_embed)} embedded, "
              f"{len(stale_ids)} removed")

    # everything above is the slow part and changes nothing on disk.
    # the writes below are fast, so we do them all under one lock
    report("saving")
    lock = write_lock if write_lock is not None else store.INDEX_LOCK
    with lock:
        # 3) store vectors (lite mode has none)
        if lite:
            pass
        elif can_reuse:
            # copy vectors for moved chunks BEFORE deleting their old points
            old_vectors = store.stored_vectors(collection, [old_id for _, old_id in moved])
            still_movable = [(chunk, old_id) for chunk, old_id in moved if old_id in old_vectors]
            if stale_ids:
                store.delete_chunks(collection, stale_ids)
            if still_movable:
                store.upsert_chunks(collection, [chunk for chunk, _ in still_movable],
                                    np.stack([old_vectors[old_id] for _, old_id in still_movable]))
            # safety net: a vector we planned to copy is gone -> just embed that chunk
            orphans = [chunk for chunk, old_id in moved if old_id not in old_vectors]
            if orphans:
                store.upsert_chunks(collection, orphans, embedder.embed([c.embedding_text() for c in orphans]))
        else:
            store.recreate_collection(collection, embedder.dim)
        if chunks_to_embed:
            store.upsert_chunks(collection, chunks_to_embed, new_vectors)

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
        languages = sorted({language_for(chunk.file_path) or "other" for chunk in unique_chunks})
        manifest = load_manifest()
        manifest[collection] = {
            "repo": f"{owner}/{name}",
            "strategy": strategy,
            "embed_model": embedder_name,
            "commit": commit_sha,
            "files": file_count,
            "chunks": len(unique_chunks),
            "index_seconds": elapsed_seconds,
            "embed_seconds": round(embed_seconds, 1),
            "graph_nodes": graph_nodes,
            "graph_edges": graph_edges,
            "languages": languages,
            "incremental": bool(can_reuse),
            "chunks_reused": reused_count,
            "chunks_embedded": len(chunks_to_embed),
            "chunks_removed": len(stale_ids),
        }
        _save_manifest(manifest)
    print(f"[index] done in {elapsed_seconds}s -> collection {collection}")
    return manifest[collection]
