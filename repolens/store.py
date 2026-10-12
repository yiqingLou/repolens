"""Vector store on top of local Qdrant (embedded mode = just a folder, no server/docker needed).

one collection per (repo, chunk strategy), e.g. "psf__requests__ast"
"""

import atexit
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from repolens import config

_client = None


def get_client():
    global _client
    if _client is None:
        config.QDRANT_DIR.mkdir(parents=True, exist_ok=True)
        _client = QdrantClient(path=str(config.QDRANT_DIR))
        atexit.register(_close_client)  # close cleanly, otherwise qdrant spams errors on exit
    return _client


def _close_client():
    global _client
    if _client is not None:
        _client.close()
        _client = None


def collection_name(repo_key, strategy):
    return f"{repo_key}__{strategy}"


def recreate_collection(name, dim):
    client = get_client()
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(name, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))


def upsert_chunks(name, chunks, vectors, batch_size=256):
    client = get_client()
    points = []
    for chunk, vector in zip(chunks, vectors):
        payload = {
            "file_path": chunk.file_path,
            "start_line": chunk.start_line,
            "end_line": chunk.end_line,
            "code": chunk.code,
            "kind": chunk.kind,
            "symbol": chunk.symbol,
            "signature": chunk.signature,
            "parent_class": chunk.parent_class,
        }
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
        results.append(hit)
    return results


def list_collections():
    client = get_client()
    return [c.name for c in client.get_collections().collections]
