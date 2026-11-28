"""Turn text into vectors.

SentenceTransformerEmbedder = the real one (downloads the model from Hugging Face once).
HashingEmbedder = offline fallback for tests / CI. bag-of-tokens, way worse, but needs no download.
"""

import hashlib
import re
import threading
from functools import lru_cache

import numpy as np

from repolens import config


class SentenceTransformerEmbedder:
    def __init__(self, model_name):
        from sentence_transformers import SentenceTransformer  # slow import, only load when needed
        print(f"[embed] loading model {model_name} (first run downloads it)")
        self.model = SentenceTransformer(model_name)
        # new name in sentence-transformers 6.x, old name as fallback
        if hasattr(self.model, "get_embedding_dimension"):
            self.dim = self.model.get_embedding_dimension()
        else:
            self.dim = self.model.get_sentence_embedding_dimension()
        self.name = model_name

        # the tokenizer isn't safe to call from two threads at once (the web server does that:
        # one thread indexing a repo, another answering a question). lock per batch, not per call,
        # so a question only waits for one small batch instead of the whole repo
        self.lock = threading.Lock()

    def embed(self, texts, batch_size=32, on_progress=None):
        all_vectors = []
        total = len(texts)
        for batch_start in range(0, total, batch_size):
            batch_texts = texts[batch_start:batch_start + batch_size]
            with self.lock:
                batch_vectors = self.model.encode(
                    batch_texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False,
                )
            all_vectors.append(np.asarray(batch_vectors, dtype=np.float32))
            if on_progress:
                on_progress(min(batch_start + batch_size, total), total)
        if not all_vectors:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.concatenate(all_vectors, axis=0)


class HashingEmbedder:
    """splits on identifiers (also snake_case / camelCase parts), hashes each token into a bucket.
        good enough to test the pipeline, NOT good enough to ship"""

    def __init__(self, dim=512):
        self.dim = dim
        self.name = "hashing"

    def _tokenize(self, text):
        raw_words = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)
        tokens = []
        for word in raw_words:
            lowered = word.lower()
            tokens.append(lowered)
            # split snake_case and camelCase so "verifyToken" also matches "token"
            sub_parts = re.split(r"_|(?<=[a-z])(?=[A-Z])", word)
            for part in sub_parts:
                if part and part.lower() != lowered:
                    tokens.append(part.lower())
        return tokens

    def embed(self, texts, batch_size=32, on_progress=None):
        all_vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_index, text in enumerate(texts):
            for token in self._tokenize(text):
                bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim
                all_vectors[row_index, bucket] += 1.0
            row_norm = np.linalg.norm(all_vectors[row_index])
            if row_norm > 0:
                all_vectors[row_index] /= row_norm
        return all_vectors


@lru_cache(maxsize=4)
def get_embedder(model_name=None):
    """cached, so asking 100 eval questions doesn't reload the model 100 times"""
    chosen_model = model_name or config.EMBED_MODEL
    if chosen_model == "none":
        raise RuntimeError("this index was built in lite mode (no vectors), so vector search isn't available")
    if chosen_model == "hashing":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(chosen_model)
