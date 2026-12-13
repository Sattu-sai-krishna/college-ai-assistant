import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from functools import lru_cache
import logging
logging.getLogger("transformers").setLevel(logging.ERROR)

from threading import Lock
_load_lock = Lock()
_model = None

def _get_model():
    with _load_lock:
        return _load_model()


def _load_model():
    """Lazy-load the model to handle import errors gracefully."""
    global _model
    if _model is None:
        try:
            if os.getenv("MINILM_DIR"):
                from rag_engine.compact import MiniLM
                _model = MiniLM(os.environ["MINILM_DIR"])
                return _model
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer("all-MiniLM-L6-v2")
            print("[OK] Embedding model loaded: all-MiniLM-L6-v2")
        except Exception as e:
            print(f"[WARN] Failed to load embedding model: {e}")
            raise
    return _model


def embed(text):
    """Embed single or list of texts with normalized embeddings."""
    model = _get_model()
    if isinstance(text, str):
        text = [text]
    embeddings = model.encode(text, normalize_embeddings=True)
    return embeddings


# ── Cached embedding for repeated queries ──
@lru_cache(maxsize=256)
def embed_cached(text):
    """
    Cache embeddings for identical query strings.
    Avoids re-computing embeddings for the same question asked multiple times.
    Returns a tuple (for hashability) — caller should convert to np.array.
    """
    model = _get_model()
    vec = model.encode([text], normalize_embeddings=True)
    return tuple(vec[0].tolist())


def embed_query(text):
    """
    Embed a single query string with caching.
    Returns numpy array ready for FAISS search.
    """
    cached = embed_cached(text)
    return np.array([cached], dtype=np.float32)


def embed_batch(texts):
    """Batch embed for efficiency (no caching — used for bulk operations)."""
    if not texts:
        return np.array([])
    model = _get_model()
    return model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)


def cosine_similarity(vec1, vec2):
    """Compute cosine similarity between two vectors."""
    if isinstance(vec1, (list, tuple)):
        vec1 = np.array(vec1)
    if isinstance(vec2, (list, tuple)):
        vec2 = np.array(vec2)
    vec1 = vec1.flatten()
    vec2 = vec2.flatten()
    dot = np.dot(vec1, vec2)
    norm = np.linalg.norm(vec1) * np.linalg.norm(vec2)
    return float(dot / norm) if norm > 0 else 0.0
