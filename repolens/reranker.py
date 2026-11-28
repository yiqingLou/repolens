"""Cross-encoder reranker.

embeddings compare question and code separately (two vectors, then cosine).
a cross-encoder reads the question AND the code together in one pass, so it's way more accurate,
but also slower -> we only run it on the ~30 candidates that survived the first round.

analogy: the first round is skimming book titles, the reranker actually opens each book.
"""

import threading
from functools import lru_cache

from repolens import config


class CrossEncoderReranker:
    def __init__(self, model_name):
        from sentence_transformers import CrossEncoder  # slow import, only when needed
        print(f"[rerank] loading model {model_name} (first run downloads it)")
        self.model = CrossEncoder(model_name, max_length=512)
        self.name = model_name
        self.lock = threading.Lock()  # same reason as the embedder: tokenizer isn't thread-safe

    def rerank(self, question, hits, top_k):
        if not hits:
            return []
        pairs = []
        for hit in hits:
            doc_text = hit.get("embedding_text") or hit["code"]
            pairs.append((question, doc_text[:config.RERANK_MAX_CHARS]))

        with self.lock:
            scores = self.model.predict(pairs, show_progress_bar=False)

        reranked = []
        for hit, score in zip(hits, scores):
            new_hit = dict(hit)
            new_hit["score"] = float(score)
            reranked.append(new_hit)
        reranked.sort(key=lambda h: h["score"], reverse=True)
        return reranked[:top_k]


class NoReranker:
    """pass-through, keeps the fused order. used when RERANK_MODEL=none or in offline tests"""

    name = "none"

    def rerank(self, question, hits, top_k):
        return hits[:top_k]


@lru_cache(maxsize=4)
def get_reranker(model_name=None):
    chosen_model = model_name or config.RERANK_MODEL
    if chosen_model == "none":
        return NoReranker()
    return CrossEncoderReranker(chosen_model)
