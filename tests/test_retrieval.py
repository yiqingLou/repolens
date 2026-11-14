from repolens.bm25 import BM25Index, normalize_word, split_identifier, tokenize
from repolens.evaluate import first_relevant_rank, parse_citations, percentile, ranges_overlap, summarize
from repolens.retriever import reciprocal_rank_fusion


# ---------------------------------------------------------------- tokenizer

def test_split_identifier_handles_snake_and_camel():
    assert split_identifier("resolve_redirects") == ["resolve", "redirects"]
    assert split_identifier("getHTTPAdapter") == ["get", "HTTP", "Adapter"]
    assert split_identifier("__init__") == ["init"]


def test_normalize_word_lines_up_word_forms():
    assert normalize_word("redirects") == normalize_word("redirect") == normalize_word("redirected")
    assert normalize_word("resolve") == normalize_word("resolved") == normalize_word("resolves")
    assert normalize_word("cookies") == normalize_word("cookie")
    assert normalize_word("queries") == normalize_word("query")
    assert normalize_word("status") == "status"  # don't eat the s in "status"


def test_question_and_identifier_share_tokens():
    question_tokens = set(tokenize("how are redirects resolved?"))
    code_tokens = set(tokenize("def resolve_redirects(self, resp, req):"))
    assert {"resolv", "redirect"} <= question_tokens & code_tokens
    assert "resolve_redirects" in code_tokens          # full name kept as a bonus token
    assert "how" not in question_tokens                # stopword
    assert "self" not in code_tokens                   # python noise


# ---------------------------------------------------------------- bm25

def _payload(chunk_id, text, file_path="a.py", start=1, end=5):
    return {"chunk_id": chunk_id, "embedding_text": text, "code": text, "file_path": file_path,
            "start_line": start, "end_line": end, "symbol": chunk_id}


def test_bm25_ranks_exact_name_first():
    index = BM25Index([
        _payload("c1", "def send(self, request): return self.adapter.send(request)"),
        _payload("c2", "def resolve_redirects(self, resp): follow the Location header"),
        _payload("c3", "def merge_cookies(jar, cookies): add cookies into the jar"),
    ])
    hits = index.search("where does it resolve redirects", top_k=3)
    assert hits[0]["chunk_id"] == "c2"
    # chunks sharing no words aren't returned at all
    assert all(h["chunk_id"] != "c3" for h in hits)


def test_bm25_handles_empty_query_and_empty_doc():
    index = BM25Index([_payload("c1", ""), _payload("c2", "def parse_url(url): ...")])
    assert index.search("the how what", top_k=5) == []   # only stopwords
    assert index.search("parse a url", top_k=5)[0]["chunk_id"] == "c2"


# ---------------------------------------------------------------- fusion

def test_rrf_rewards_chunks_both_lists_like():
    vector_hits = [{"chunk_id": "x", "score": 0.9}, {"chunk_id": "both", "score": 0.8}]
    keyword_hits = [{"chunk_id": "y", "score": 12.0}, {"chunk_id": "both", "score": 11.0}]
    fused = reciprocal_rank_fusion([vector_hits, keyword_hits], k=60)
    assert fused[0]["chunk_id"] == "both"
    assert abs(fused[0]["score"] - (1 / 62 + 1 / 62)) < 1e-9
    assert {h["chunk_id"] for h in fused} == {"x", "y", "both"}


# ---------------------------------------------------------------- eval helpers

ANSWERS = [{"file": "src/s.py", "start": 100, "end": 150, "symbol": "f"}]


def _hit(file_path, start, end):
    return {"file_path": file_path, "start_line": start, "end_line": end}


def test_rank_uses_same_file_and_line_overlap():
    hits = [_hit("src/other.py", 100, 150), _hit("src/s.py", 10, 20), _hit("src/s.py", 140, 200)]
    assert first_relevant_rank(hits, ANSWERS) == 3
    assert first_relevant_rank(hits[:2], ANSWERS) is None
    assert ranges_overlap(1, 5, 5, 9) and not ranges_overlap(1, 4, 5, 9)


def test_parse_citations():
    text = "It is in [src/s.py:120-130] and also [src/t.py:7]. Not [this one] or [x:y]."
    assert parse_citations(text) == [("src/s.py", 120, 130), ("src/t.py", 7, 7)]


def test_summarize_metrics():
    records = [
        {"rank": 1, "total_ms": 10.0},
        {"rank": 2, "total_ms": 20.0},
        {"rank": None, "total_ms": 30.0},
        {"rank": 9, "total_ms": 40.0},   # outside k=8 -> counts as a miss
    ]
    summary = summarize(records, k=8)
    assert summary["recall_at_1"] == 0.25
    assert summary["recall_at_k"] == 0.5
    assert abs(summary["mrr"] - (1.0 + 0.5) / 4) < 1e-9
    assert summary["p50_ms"] == 25.0
    assert percentile([5.0], 95) == 5.0
