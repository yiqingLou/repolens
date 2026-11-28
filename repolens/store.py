"""Vector store on top of local Qdrant (embedded mode = just a folder, no server/docker needed).

one collection per (repo, chunk strategy), e.g. "psf__requests__ast"
"""

import atexit
import hashlib
import threading
import uuid

import numpy as np

from repolens import config

# qdrant is imported inside the functions that need it, not up here.
# lite mode (REPOLENS_EMBED_MODEL=none) has no vectors at all, so it never pays for loading it

_client = None
_client_path = None

# one lock for "reading or writing an index" (qdrant local mode, the bm25 pickle and the graph sqlite
# aren't safe to read while they're being rewritten). the CLI is single-threaded so this costs nothing
# there; the web server answers questions while another thread indexes, so it matters there.
INDEX_LOCK = threading.RLock()


def get_client():
    """one client per qdrant folder. if config.DATA_DIR changed (eval does that) we reopen"""
    global _client, _client_path
    wanted_path = str(config.qdrant_dir())
    if _client is not None and _client_path != wanted_path:
        _close_client()
    if _client is None:
        from qdrant_client import QdrantClient
        config.qdrant_dir().mkdir(parents=True, exist_ok=True)
        _client = QdrantClient(path=wanted_path)
        _client_path = wanted_path
    return _client


def _close_client():
    global _client, _client_path
    if _client is not None:
        _client.close()
        _client = None
        _client_path = None


atexit.register(_close_client)  # close cleanly, otherwise qdrant spams errors on exit


def collection_name(repo_key, strategy):
    return f"{repo_key}__{strategy}"


def content_hash(chunk):
    """fingerprint of exactly the text we embed. same text -> same hash -> same vector,
        so on a re-index we can reuse the old vector instead of running the model again.
        (line numbers aren't part of that text, so a function that just moved down still matches)"""
    return hashlib.sha1(chunk.embedding_text().encode("utf-8")).hexdigest()


def chunk_payload(chunk):
    """everything we need to show a hit later, without re-reading the file"""
    return {
        "content_hash": content_hash(chunk),
        "chunk_id": chunk.chunk_id,
        "file_path": chunk.file_path,
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
        "code": chunk.code,
        "kind": chunk.kind,
        "symbol": chunk.symbol,
        "signature": chunk.signature,
        "parent_class": chunk.parent_class,
        "embedding_text": chunk.embedding_text(),
    }


def recreate_collection(name, dim):
    from qdrant_client.models import Distance, VectorParams
    client = get_client()
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(name, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))


def collection_dim(name):
    """vector size of an existing collection, or None if there isn't one"""
    client = get_client()
    if not client.collection_exists(name):
        return None
    return client.get_collection(name).config.params.vectors.size


def stored_hashes(name):
    """{chunk_id: content_hash} for everything in the collection (hash is None for pre-week-5 indexes)"""
    client = get_client()
    hashes = {}
    next_offset = None
    while True:
        points, next_offset = client.scroll(collection_name=name, limit=1000, offset=next_offset,
                                            with_payload=["content_hash"], with_vectors=False)
        for point in points:
            hashes[uuid.UUID(str(point.id)).hex] = (point.payload or {}).get("content_hash")
        if next_offset is None:
            break
    return hashes


def stored_vectors(name, chunk_ids, batch_size=256):
    """{chunk_id: vector} for the given ids"""
    client = get_client()
    vectors = {}
    id_list = list(chunk_ids)
    for start in range(0, len(id_list), batch_size):
        point_ids = [str(uuid.UUID(chunk_id)) for chunk_id in id_list[start:start + batch_size]]
        for point in client.retrieve(collection_name=name, ids=point_ids, with_vectors=True, with_payload=False):
            vectors[uuid.UUID(str(point.id)).hex] = np.asarray(point.vector, dtype=np.float32)
    return vectors


def delete_chunks(name, chunk_ids, batch_size=256):
    from qdrant_client.models import PointIdsList
    client = get_client()
    id_list = [str(uuid.UUID(chunk_id)) for chunk_id in chunk_ids]
    for start in range(0, len(id_list), batch_size):
        client.delete(collection_name=name, points_selector=PointIdsList(points=id_list[start:start + batch_size]))


def upsert_chunks(name, chunks, vectors, batch_size=256):
    from qdrant_client.models import PointStruct
    client = get_client()
    points = []
    for chunk, vector in zip(chunks, vectors):
        payload = chunk_payload(chunk)
        # qdrant wants int or uuid ids, so turn our md5 into a uuid
        point_id = str(uuid.UUID(chunk.chunk_id))
        points.append(PointStruct(id=point_id, vector=vector.tolist(), payload=payload))

    for start in range(0, len(points), batch_size):
        client.upsert(collection_name=name, points=points[start:start + batch_size])


def search(name, query_vector, top_k=config.TOP_K):
    client = get_client()
    response = client.query_points(collection_name=name, query=query_vector.tolist(), limit=top_k, with_payload=True)
    results = []
    for point in response.points:
        hit = dict(point.payload)
        hit["score"] = float(point.score)
        if "chunk_id" not in hit:
            # indexes built in week 1 didn't store chunk_id -> rebuild it from the point id
            hit["chunk_id"] = uuid.UUID(str(point.id)).hex
        results.append(hit)
    return results


def list_collections():
    client = get_client()
    return [c.name for c in client.get_collections().collections]
