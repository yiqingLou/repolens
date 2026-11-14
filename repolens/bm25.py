"""Keyword search (BM25) - the other half of hybrid search.

why we need it: embeddings are good at meaning ("where is login handled") but bad at exact names
(`verify_token`, `resolve_redirects`). BM25 is basically smart word counting, so exact names win.

the tokenizer is code-aware:
  "resolveRedirects" / "resolve_redirects" -> resolv, redirect   (+ the full name as one token)
so a question in plain English can still match an identifier.
"""

import pickle
import re

from rank_bm25 import BM25Okapi

from repolens import config

# words that show up everywhere and tell us nothing
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "be", "been", "do", "does", "did", "how", "what", "where",
    "which", "who", "whom", "when", "why", "of", "in", "on", "at", "to", "for", "from", "by", "with",
    "and", "or", "not", "it", "its", "this", "that", "these", "those", "there", "here", "into", "as",
    "if", "then", "than", "so", "can", "could", "should", "would", "will", "get", "gets", "i", "we",
    "you", "my", "our", "your", "me", "about", "any", "all", "some", "code", "function", "method",
    "class", "file", "implemented", "implement", "handled", "happens", "work", "works",
    # python noise
    "self", "cls", "def", "return", "none", "true", "false", "import", "pass", "elif", "else", "py",
}


def normalize_word(word):
    """tiny stemmer so redirects/redirected/redirect and resolve/resolved/resolving all line up.
        not a real Porter stemmer, just consistent enough for code + questions"""
    w = word.lower()
    if len(w) <= 3:
        return w

    # plurals
    if w.endswith("ies"):
        w = w[:-3] + "i"
    elif w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]

    # verb endings
    if w.endswith("ing") and len(w) > 5:
        w = w[:-3]
    elif w.endswith("ed") and len(w) > 4:
        w = w[:-2]

    # trailing e / y so "resolve" == "resolv" and "query" == "queri"
    if w.endswith("e") and len(w) > 3:
        w = w[:-1]
    elif w.endswith("y") and len(w) > 3:
        w = w[:-1] + "i"
    return w


def split_identifier(word):
    """resolve_redirects -> [resolve, redirects], getHTTPAdapter -> [get, HTTP, Adapter]"""
    pieces = []
    for snake_part in word.split("_"):
        if not snake_part:
            continue
        camel_parts = re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", snake_part)
        pieces.extend(camel_parts)
    return pieces


def tokenize(text):
    tokens = []
    raw_words = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)
    for raw_word in raw_words:
        sub_words = split_identifier(raw_word)

        # keep the whole identifier too, so an exact name match scores extra
        if len(sub_words) > 1:
            full_name = raw_word.lower().strip("_")
            if full_name and full_name not in STOPWORDS:
                tokens.append(full_name)

        for sub_word in sub_words:
            lowered = sub_word.lower()
            if lowered in STOPWORDS or len(lowered) < 2:
                continue
            tokens.append(normalize_word(lowered))
    return tokens


class BM25Index:
    """holds the chunk payloads + a BM25Okapi over their tokens. saved as one pickle per collection"""

    def __init__(self, payloads):
        self.payloads = payloads
        tokenized_corpus = [tokenize(payload["embedding_text"]) for payload in payloads]
        # empty docs make BM25Okapi divide by zero on avg length, give them a dummy token
        tokenized_corpus = [tokens if tokens else ["_empty_"] for tokens in tokenized_corpus]
        self.bm25 = BM25Okapi(tokenized_corpus)
        # remember which words each doc has, so we can drop docs with zero overlap.
        # (can't just drop score <= 0: a word in half the docs gets idf 0, even if it matches)
        self.doc_token_sets = [set(tokens) for tokens in tokenized_corpus]

    def search(self, question, top_k):
        query_tokens = tokenize(question)
        if not query_tokens:
            return []
        all_scores = self.bm25.get_scores(query_tokens)
        query_token_set = set(query_tokens)

        ranked_indexes = sorted(range(len(all_scores)), key=lambda i: all_scores[i], reverse=True)
        results = []
        for doc_index in ranked_indexes:
            shares_a_word = bool(query_token_set & self.doc_token_sets[doc_index])
            if not shares_a_word:
                continue  # no shared words at all, not worth returning
            hit = dict(self.payloads[doc_index])
            hit["score"] = float(all_scores[doc_index])
            results.append(hit)
            if len(results) == top_k:
                break
        return results


def _index_path(collection):
    return config.bm25_dir() / f"{collection}.pkl"


def build_and_save(collection, payloads):
    index = BM25Index(payloads)
    path = _index_path(collection)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(index, f)
    return index


_loaded = {}


def load(collection):
    path = _index_path(collection)
    cache_key = str(path)
    if cache_key in _loaded:
        return _loaded[cache_key]
    if not path.exists():
        raise RuntimeError(f"no BM25 index for {collection}. re-run `index` (week 1 indexes don't have one)")
    with open(path, "rb") as f:
        index = pickle.load(f)
    _loaded[cache_key] = index
    return index


def forget(collection):
    """drop the cached copy after a re-index"""
    _loaded.pop(str(_index_path(collection)), None)
