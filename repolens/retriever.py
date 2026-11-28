"""Query side: question -> ranked code chunks.

modes:
  vector         embeddings only (week 1)
  bm25           keyword only
  hybrid         vector top 30 + bm25 top 30, merged with Reciprocal Rank Fusion
  hybrid-rerank  hybrid, then a cross-encoder re-scores the fused top 30
  graph          hybrid-rerank + call graph:
                   1. callers/callees of the top 10 fused hits join the rerank candidates
                   2. "who calls X" / "what does X call" questions get answered straight from the graph
  keyword-graph  BM25 + call graph only (default). no embedding model, no reranker.
                 best scores on our benchmark AND ~2 ms instead of ~2 s, see README "Results".
                 (an index built with REPOLENS_EMBED_MODEL=none always behaves like this)
"""

import re
import time

from repolens import bm25, config, graph, store
from repolens.embedder import get_embedder
from repolens.indexer import load_manifest
from repolens.repo import parse_repo_url, repo_id
from repolens.reranker import get_reranker

# "which helpers does X call" -> look DOWN the graph (callees)
CALLEES_PATTERNS = [
    r"\bdoes \S+ (call|use|invoke)\b",
    r"\bwhat does .+ (call|use|invoke|rely on|depend on)\b",
    r"\b(which|what) .+ does .+ (call|use|invoke|rely on|depend on|delegate to)\b",
    r"\bcallees? of\b",
    r"\bdelegate[sd]? to\b",
]
# "who calls X" -> look UP the graph (callers)
CALLERS_PATTERNS = [
    r"\b(who|what) (calls|invokes|uses)\b",
    r"\b(which|what) (\w+ )?(functions?|methods?|code|places?|callers?|parts?) (call|calls|invoke|invokes|use|uses|trigger|triggers)\b",
    r"\bcallers? of\b",
    r"\bcalled (from|by)\b",
    r"\bwhere (is|are|does) .+ (called|invoked|used|get called)\b",
]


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


def detect_relation(question):
    """'callers' / 'callees' / None, from the wording of the question"""
    lowered = question.lower()
    for pattern in CALLEES_PATTERNS:
        if re.search(pattern, lowered):
            return "callees"
    for pattern in CALLERS_PATTERNS:
        if re.search(pattern, lowered):
            return "callers"
    return None


def code_like_names(question):
    """pull identifiers out of a question: `resolve_proxies`, Session.send, parseBody(), BaseClient._send
        plain english words are skipped so "send" in a sentence doesn't count"""
    names = []
    for backticked in re.findall(r"`([^`]+)`", question):
        names.append(backticked.strip("()"))
    for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*(?:\(\))?", question):
        bare = token[:-2] if token.endswith("()") else token
        looks_like_code = (
            "_" in bare
            or "." in bare
            or token.endswith("()")
            or re.search(r"[a-z][A-Z]", bare) is not None   # camelCase
            or re.match(r"[A-Z][a-z]+[A-Z]", bare) is not None  # PascalCase like HonoBase
        )
        if looks_like_code:
            names.append(bare)
    # longest first: "Session.send" before "send"
    return sorted(dict.fromkeys(names), key=len, reverse=True)


_payload_maps = {}


def _payload_map(collection):
    """chunk_id -> payload, built from the bm25 index (it already holds every chunk)"""
    keyword_index = bm25.load(collection)
    cache_key = id(keyword_index)  # a re-index makes a new index object -> new map
    if cache_key not in _payload_maps:
        _payload_maps.clear()
        _payload_maps[cache_key] = {p["chunk_id"]: p for p in keyword_index.payloads}
    return _payload_maps[cache_key]


def _hits_for_heads(collection, head_ids):
    payloads = _payload_map(collection)
    hits = []
    for head_id in head_ids:
        if head_id in payloads:
            hit = dict(payloads[head_id])
            hit["score"] = 0.0
            hits.append(hit)
    return hits


def _graph_expand(collection, call_graph, fused_hits):
    """add callers/callees of the top seeds to the candidate list (no duplicates)"""
    candidates = list(fused_hits[:config.CANDIDATES])
    seen_ids = {hit["chunk_id"] for hit in candidates}
    for seed in fused_hits[:config.GRAPH_SEEDS]:
        head_id = call_graph.head_of(seed["chunk_id"])
        if head_id is None:
            continue  # module code / class header / type, not a graph node
        neighbor_ids = call_graph.neighbors(head_id, limit_each=config.GRAPH_NEIGHBORS_PER_SEED)
        for neighbor_hit in _hits_for_heads(collection, neighbor_ids):
            if neighbor_hit["chunk_id"] not in seen_ids:
                seen_ids.add(neighbor_hit["chunk_id"])
                candidates.append(neighbor_hit)
    return candidates


def _graph_route(collection, call_graph, question, relation, fallback_hit):
    """for relationship questions: find the function the question is about, return its callers/callees"""
    target_heads = []
    for name in code_like_names(question):
        target_heads = call_graph.find(name)
        if target_heads:
            break
    if not target_heads and fallback_hit is not None:
        # question doesn't name it ("who calls the proxy resolver?") -> assume it's the best search hit
        fallback_head = call_graph.head_of(fallback_hit["chunk_id"])
        target_heads = [fallback_head] if fallback_head else []

    related_ids = []
    for head_id in target_heads[:3]:
        if relation == "callers":
            related_ids.extend(call_graph.callers(head_id, limit=config.GRAPH_ROUTED_MAX))
        else:
            related_ids.extend(call_graph.callees(head_id, limit=config.GRAPH_ROUTED_MAX))
    related_ids = list(dict.fromkeys(related_ids))[:config.GRAPH_ROUTED_MAX]
    return _hits_for_heads(collection, related_ids)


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
    with store.INDEX_LOCK:  # don't read an index while the web server is rewriting it
        return _retrieve(url, question, strategy, mode, top_k, rerank_model, timings)


def _retrieve(url, question, strategy, mode, top_k, rerank_model, timings):
    if mode not in config.MODES:
        raise RuntimeError(f"unknown mode '{mode}', pick one of {config.MODES}")

    owner, name = parse_repo_url(url)
    collection = store.collection_name(repo_id(owner, name), strategy)
    manifest = load_manifest()
    if collection not in manifest:
        raise RuntimeError(f"{owner}/{name} isn't indexed with strategy '{strategy}' yet. run `index` first")
    index_info = manifest[collection]

    # lite indexes (REPOLENS_EMBED_MODEL=none) have no vectors: every mode then runs on keywords alone
    has_vectors = index_info["embed_model"] != "none"
    if mode == "vector" and not has_vectors:
        raise RuntimeError("this index was built in lite mode (no vectors). use --mode bm25 or keyword-graph")
    # keyword-graph = BM25 + call graph and nothing else: no embedding model, no reranker
    use_vectors = has_vectors and mode != "keyword-graph"
    if mode == "keyword-graph":
        rerank_model = "none"
        mode = "graph"

    # no graph (fixed chunks, or an index from before week 3) -> graph mode quietly becomes hybrid-rerank
    if mode == "graph" and not graph.exists(collection):
        mode = "hybrid-rerank"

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
        vector_hits = []
        if use_vectors:
            vector_hits = _vector_search(collection, question, index_info["embed_model"], config.CANDIDATES)
        after_vector = time.perf_counter()
        keyword_hits = _keyword_search(collection, question, config.CANDIDATES)
        after_keyword = time.perf_counter()
        fused_hits = reciprocal_rank_fusion([vector_hits, keyword_hits])
        timings["vector_ms"] = (after_vector - started_at) * 1000
        timings["bm25_ms"] = (after_keyword - after_vector) * 1000

        if mode == "hybrid":
            hits = fused_hits[:top_k]

        elif mode == "hybrid-rerank":
            rerank_started_at = time.perf_counter()
            reranker = get_reranker(rerank_model)
            hits = reranker.rerank(question, fused_hits[:config.CANDIDATES], top_k)
            timings["rerank_ms"] = (time.perf_counter() - rerank_started_at) * 1000

        else:  # graph
            graph_started_at = time.perf_counter()
            call_graph = graph.load(collection)
            candidates = _graph_expand(collection, call_graph, fused_hits)

            relation = detect_relation(question)
            routed = []
            if relation is not None:
                fallback_hit = fused_hits[0] if fused_hits else None
                routed = _graph_route(collection, call_graph, question, relation, fallback_hit)
                candidate_ids = {hit["chunk_id"] for hit in candidates}
                candidates.extend(hit for hit in routed if hit["chunk_id"] not in candidate_ids)
            timings["graph_ms"] = (time.perf_counter() - graph_started_at) * 1000

            rerank_started_at = time.perf_counter()
            reranker = get_reranker(rerank_model)
            reranked = reranker.rerank(question, candidates, len(candidates))
            timings["rerank_ms"] = (time.perf_counter() - rerank_started_at) * 1000

            if routed:
                # graph answers go first (best reranker score first), then everything else
                routed_ids = {hit["chunk_id"] for hit in routed}
                reranked_routed = [hit for hit in reranked if hit["chunk_id"] in routed_ids]
                rest = [hit for hit in reranked if hit["chunk_id"] not in routed_ids]
                hits = (reranked_routed + rest)[:top_k]
                timings["routed"] = relation
            else:
                hits = reranked[:top_k]

    timings["total_ms"] = (time.perf_counter() - started_at) * 1000

    # attach a github link so citations are clickable
    commit_sha = index_info["commit"]
    for hit in hits:
        hit["url"] = (
            f"https://github.com/{owner}/{name}/blob/{commit_sha}/{hit['file_path']}"
            f"#L{hit['start_line']}-L{hit['end_line']}"
        )
    return hits
