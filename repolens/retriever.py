"""Query side: question -> ranked code chunks.

modes:
  vector         embeddings only (week 1)
  bm25           keyword only
  hybrid         vector top 30 + bm25 top 30, merged with Reciprocal Rank Fusion
  hybrid-rerank  hybrid, then a cross-encoder re-scores the fused top 30 (default)
"""

import time

from repolens import bm25, config, store
from repolens.embedder import get_embedder
from repolens.indexer import load_manifest
from repolens.repo import parse_repo_url, repo_id
from repolens.reranker import get_reranker


def reciprocal_rank_fusion(ranked_lists, k=config.RRF_K):
    """merge several ranked lists into one.

    each chunk gets sum(1 / (k + rank)) over every list it shows up in.
    example with k=60: rank 1 in vector + rank 3 in bm25 -> 1/61 + 1/63 = 0.0323
                       rank 1 in vector only            -> 1/61        = 0.0164
    so stuff that BOTH retrievers like floats to the top, and we never compare raw scores
    (cosine 0.4 vs bm25 12.7 aren't on the same scale anyway)."""
    fused_scores = {}
    best_hit_for_id = {}
    for ranked_hits in ranked_lists:
        for rank, hit in enumerate(ranked_hits, start=1):
            chunk_id = hit["chunk_id"]
            contribution = 1.0 / (k + rank)
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + contribution
            if chunk_id not in best_hit_for_id:
                best_hit_for_id[chunk_id] = hit

    fused_hits = []
    for chunk_id, fused_score in fused_scores.items():
        hit = dict(best_hit_for_id[chunk_id])
        hit["score"] = fused_score
        fused_hits.append(hit)
    fused_hits.sort(key=lambda h: h["score"], reverse=True)
    return fused_hits


def _vector_search(collection, question, embed_model_name, top_k):
    # must use the same embedder the index was built with, or the vectors mean nothing
    embedder = get_embedder(embed_model_name)
    query_vector = embedder.embed([question])[0]
    return store.search(collection, query_vector, top_k=top_k)


def _keyword_search(collection, question, top_k):
    keyword_index = bm25.load(collection)
    return keyword_index.search(question, top_k)


def retrieve(url, question, strategy="ast", mode=config.DEFAULT_MODE, top_k=config.TOP_K,
             rerank_model=None, timings=None):
    """returns the top_k hits (dicts with file_path, start_line, end_line, code, symbol, score, url).
        pass a dict as `timings` to get per-stage milliseconds back (the eval uses it)"""
    if mode not in config.MODES:
        raise RuntimeError(f"unknown mode '{mode}', pick one of {config.MODES}")

    owner, name = parse_repo_url(url)
    collection = store.collection_name(repo_id(owner, name), strategy)
    manifest = load_manifest()
    if collection not in manifest:
        raise RuntimeError(f"{owner}/{name} isn't indexed with strategy '{strategy}' yet. run `index` first")
    index_info = manifest[collection]

    if timings is None:
        timings = {}
    started_at = time.perf_counter()

    if mode == "vector":
        hits = _vector_search(collection, question, index_info["embed_model"], top_k)
        timings["vector_ms"] = (time.perf_counter() - started_at) * 1000

    elif mode == "bm25":
        hits = _keyword_search(collection, question, top_k)
        timings["bm25_ms"] = (time.perf_counter() - started_at) * 1000

    else:
        vector_hits = _vector_search(collection, question, index_info["embed_model"], config.CANDIDATES)
        after_vector = time.perf_counter()
        keyword_hits = _keyword_search(collection, question, config.CANDIDATES)
        after_keyword = time.perf_counter()
        fused_hits = reciprocal_rank_fusion([vector_hits, keyword_hits])
        timings["vector_ms"] = (after_vector - started_at) * 1000
        timings["bm25_ms"] = (after_keyword - after_vector) * 1000

        if mode == "hybrid":
            hits = fused_hits[:top_k]
        else:
            rerank_started_at = time.perf_counter()
            reranker = get_reranker(rerank_model)
            hits = reranker.rerank(question, fused_hits[:config.CANDIDATES], top_k)
            timings["rerank_ms"] = (time.perf_counter() - rerank_started_at) * 1000

    timings["total_ms"] = (time.perf_counter() - started_at) * 1000

    # attach a github link so citations are clickable
    commit_sha = index_info["commit"]
    for hit in hits:
        hit["url"] = (
            f"https://github.com/{owner}/{name}/blob/{commit_sha}/{hit['file_path']}"
            f"#L{hit['start_line']}-L{hit['end_line']}"
        )
    return hits
