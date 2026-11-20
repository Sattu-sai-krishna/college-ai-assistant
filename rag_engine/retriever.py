"""
rag_engine/retriever.py — FAISS vector retrieval with LRU cache,
adaptive threshold filtering, keyword re-ranking, and relevance scores.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import faiss
import numpy as np
from functools import lru_cache
from hashlib import md5
from rag_engine.embedder import embed_query
from utils.config import VECTOR_PATH, CHUNKS_PATH, RETRIEVAL_TOP_K, SIMILARITY_THRESHOLD

# ── Module-level state (loaded once at startup) ──
_index: faiss.Index | None = None
_chunks: list = []


def load_index():
    """Load FAISS index and chunks from disk. Called once at startup."""
    global _index, _chunks
    try:
        _index = faiss.read_index(VECTOR_PATH)
        _chunks = list(np.load(CHUNKS_PATH, allow_pickle=True))
        print(f"[OK] Loaded {len(_chunks)} chunks from knowledge base")
    except Exception as e:
        print(f"[WARN] Could not load index: {e}")
        _index = None
        _chunks = []

# Load at module import time
load_index()


# ── LRU cache keyed on query hash to avoid recomputing FAISS search ──
_retrieval_cache: dict = {}
_CACHE_MAX = 512

def _cache_key(question: str, k: int) -> str:
    """Create a deterministic cache key from question + k."""
    return md5(f"{question.strip().lower()}|{k}".encode()).hexdigest()


def _invalidate_cache():
    """Clear retrieval cache when index is reloaded."""
    global _retrieval_cache
    _retrieval_cache.clear()


# ── Stop words for keyword re-ranking ──
_STOP_WORDS = frozenset({
    "what", "is", "are", "the", "a", "an", "how", "when", "where", "who",
    "which", "tell", "me", "about", "give", "and", "or", "in", "of", "to",
    "for", "do", "does", "can", "could", "would", "should", "please",
    "this", "that", "it", "be", "have", "has", "was", "were", "will",
    "with", "from", "at", "by", "on", "any", "all", "my", "your",
})


def retrieve(question: str, k: int | None = None):
    """
    Retrieve top-k most relevant chunks with re-ranking and caching.

    Returns:
        (results, best_score)  where results = [(chunk_text, score), ...]
    """
    if k is None:
        k = RETRIEVAL_TOP_K

    if _index is None or len(_chunks) == 0:
        return [], 0.0

    # ── Check cache ──
    ckey = _cache_key(question, k)
    if ckey in _retrieval_cache:
        return _retrieval_cache[ckey]

    try:
        # Embed the question (embedding is already cached in embedder.py)
        query_vec = embed_query(question)

        # Retrieve 2× candidates for re-ranking headroom
        fetch_k = min(k * 2, _index.ntotal)
        distances, indices = _index.search(query_vec, fetch_k)

        candidates = []
        for i, idx in enumerate(indices[0]):
            if 0 <= idx < len(_chunks):
                chunk = str(_chunks[idx]).strip()
                score = float(distances[0][i])
                if chunk and score > 0:
                    candidates.append((chunk, score))

        # ── Adaptive threshold based on score distribution ──
        if candidates:
            scores = [s for _, s in candidates]
            mean_score = sum(scores) / len(scores)
            # Keep chunks scoring above 40 % of the mean, but at least 0.15
            threshold = max(mean_score * 0.4, 0.15)
            candidates = [(c, s) for c, s in candidates if s >= threshold]

        # ── Keyword re-ranking (70 % FAISS + 30 % keyword overlap) ──
        q_keywords = {
            w for w in question.lower().split() if w not in _STOP_WORDS and len(w) > 2
        }

        def _rerank(chunk_text: str, faiss_score: float) -> float:
            if not q_keywords:
                return faiss_score
            chunk_words = set(chunk_text.lower().split())
            keyword_hits = len(q_keywords & chunk_words)
            keyword_ratio = keyword_hits / len(q_keywords)
            return faiss_score * 0.7 + keyword_ratio * 0.3

        candidates = [(c, _rerank(c, s)) for c, s in candidates]
        candidates.sort(key=lambda x: x[1], reverse=True)

        # ── Deduplicate (first 80 chars) ──
        seen: set[str] = set()
        unique_results: list[tuple[str, float]] = []
        for chunk, score in candidates:
            key = chunk[:80].lower().strip()
            if key not in seen:
                seen.add(key)
                unique_results.append((chunk, round(score, 4)))

        unique_results = unique_results[:k]
        best_score = unique_results[0][1] if unique_results else 0.0
        result = (unique_results, best_score)

        # ── Store in cache (bounded) ──
        if len(_retrieval_cache) >= _CACHE_MAX:
            # Evict oldest half
            keys = list(_retrieval_cache.keys())
            for old in keys[: len(keys) // 2]:
                del _retrieval_cache[old]
        _retrieval_cache[ckey] = result

        return result

    except Exception as e:
        print(f"[ERR] Retrieval error: {e}")
        return [], 0.0


def get_contexts(question: str, k: int | None = None):
    """
    Convenience: returns just text chunks (no scores).
    Backward compatible with old callers.
    """
    results, best_score = retrieve(question, k)
    contexts = [chunk for chunk, _ in results]
    return contexts, best_score


def reload_index():
    """Reload FAISS index after self-learning updates and clear cache."""
    load_index()
    _invalidate_cache()