"""
self_learning/learner.py — Quality-gated self-learning with strict
duplicate detection (cosine > 0.95 = skip), batch updates,
max knowledge base size limit, and thread-safe writes.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import faiss
import numpy as np
import threading
from rag_engine.embedder import embed, embed_batch, cosine_similarity
from utils.config import (
    DUPLICATE_SIMILARITY,
    LEARNING_QUALITY_THRESHOLD,
    LEARNING_MIN_QUESTION_LEN,
    MAX_KNOWLEDGE_BASE_SIZE,
)

FAISS_PATH = "embeddings/college_index.faiss"
CHUNKS_PATH = "embeddings/chunks.npy"

# Thread lock for safe concurrent FAISS writes
_write_lock = threading.Lock()

# ── Batch buffer — accumulate learns then flush together ──
_batch_buffer: list[tuple[str, str]] = []
_BATCH_FLUSH_SIZE = 5                  # flush every N learns


def _score_answer_quality(question: str, answer: str) -> float:
    """
    Score an answer's quality before deciding whether to learn it.
    Returns 0.0–1.0.
    """
    score = 0.5

    # Length signals
    if len(answer) > 100:
        score += 0.1
    if len(answer) > 300:
        score += 0.1
    if len(answer) < 30:
        score -= 0.2

    # Formatting signals (structured answers are better)
    if any(m in answer for m in ["•", "- ", "1.", "**", "| "]):
        score += 0.1

    # Negative signals
    bad = ["error", "sorry", "i don't know", "unavailable", "try again", "cannot help"]
    if any(b in answer.lower() for b in bad):
        score -= 0.4

    # Relevance: do question keywords appear in answer?
    q_words = set(question.lower().split()) - {
        "what", "is", "the", "a", "how", "when", "where", "who", "which",
    }
    a_lower = answer.lower()
    hits = sum(1 for w in q_words if w in a_lower)
    score += (hits / max(len(q_words), 1)) * 0.2

    return max(0.0, min(1.0, round(score, 2)))


def _is_duplicate(new_vec: np.ndarray, index: faiss.Index) -> bool:
    """
    Strict duplicate detection using cosine similarity.
    Threshold is configurable via DUPLICATE_SIMILARITY (default 0.95).
    """
    if index.ntotal == 0:
        return False
    distances, _ = index.search(new_vec, 1)
    best_sim = float(distances[0][0])
    return best_sim > DUPLICATE_SIMILARITY


def _check_size_limit(current_size: int) -> bool:
    """Return True if we're within the max knowledge base size."""
    return current_size < MAX_KNOWLEDGE_BASE_SIZE


def learn(question: str, answer: str):
    """
    Quality-gated self-learning with batching.
    Accumulates in a buffer; flushes to disk every _BATCH_FLUSH_SIZE learns.
    """
    global _batch_buffer

    try:
        # ── Quality gates ──
        if len(answer) < LEARNING_QUALITY_THRESHOLD:
            return
        if len(question.strip()) < LEARNING_MIN_QUESTION_LEN:
            return

        quality = _score_answer_quality(question, answer)
        if quality < 0.4:
            print(f"[SKIP] Low quality ({quality:.2f}): {question[:40]}...")
            return

        # Add to batch buffer
        _batch_buffer.append((question, answer))

        # Flush when buffer is full
        if len(_batch_buffer) >= _BATCH_FLUSH_SIZE:
            _flush_batch()

    except Exception as e:
        print(f"[WARN] Learning error (non-critical): {e}")


def _flush_batch():
    """Write accumulated batch to FAISS index in one disk operation."""
    global _batch_buffer

    if not _batch_buffer:
        return

    items = _batch_buffer.copy()
    _batch_buffer.clear()

    try:
        with _write_lock:
            index = faiss.read_index(FAISS_PATH)
            chunks = list(np.load(CHUNKS_PATH, allow_pickle=True))

            # ── Size limit check ──
            if not _check_size_limit(len(chunks)):
                print(f"[WARN] Knowledge base at max size ({MAX_KNOWLEDGE_BASE_SIZE}). Skipping.")
                return

            new_texts = []
            new_vecs_list = []

            for q, a in items:
                learn_text = f"Question: {q.strip()}\nAnswer: {a.strip()[:500]}"
                new_vec = embed(learn_text)

                # ── Strict duplicate check (cosine > 0.95 = skip) ──
                if _is_duplicate(new_vec, index):
                    print(f"[SKIP] Duplicate (sim > {DUPLICATE_SIMILARITY}): {q[:40]}...")
                    continue

                # Check size limit per item
                if len(chunks) + len(new_texts) >= MAX_KNOWLEDGE_BASE_SIZE:
                    print(f"[WARN] KB size limit reached during batch. Stopping.")
                    break

                new_texts.append(learn_text)
                new_vecs_list.append(new_vec)

            if not new_texts:
                return

            # ── Batch add to index ──
            all_vecs = np.vstack(new_vecs_list)
            index.add(all_vecs)
            chunks.extend(new_texts)

            # ── Single disk write ──
            faiss.write_index(index, FAISS_PATH)
            np.save(CHUNKS_PATH, np.array(chunks, dtype=object))

            print(f"[OK] Batch learned {len(new_texts)} items. Total: {len(chunks)}")

    except Exception as e:
        print(f"[WARN] Batch flush error: {e}")


def force_flush():
    """Force-flush the batch buffer (call on shutdown or /clear)."""
    _flush_batch()


def learn_from_feedback(question: str, answer: str, rating: str):
    """
    Adjust learning based on user feedback.
    - Thumbs up: ensure the Q&A is in the index (learn it if not)
    - Thumbs down: try to remove it from the index
    """
    try:
        if rating == "up":
            with _write_lock:
                index = faiss.read_index(FAISS_PATH)
                chunks = list(np.load(CHUNKS_PATH, allow_pickle=True))

                learn_text = f"Question: {question.strip()}\nAnswer: {answer.strip()[:500]}"
                new_vec = embed(learn_text)

                # Check if already exists (strict)
                if _is_duplicate(new_vec, index):
                    return

                if not _check_size_limit(len(chunks)):
                    return

                index.add(new_vec)
                chunks.append(learn_text)
                faiss.write_index(index, FAISS_PATH)
                np.save(CHUNKS_PATH, np.array(chunks, dtype=object))
                print(f"[OK] Force-learned from positive feedback: {question[:40]}...")

        elif rating == "down":
            with _write_lock:
                index = faiss.read_index(FAISS_PATH)
                chunks = list(np.load(CHUNKS_PATH, allow_pickle=True))

                learn_text = f"Question: {question.strip()}\nAnswer: {answer.strip()[:500]}"
                new_vec = embed(learn_text)

                if index.ntotal == 0:
                    return

                distances, indices_found = index.search(new_vec, 1)
                best_sim = float(distances[0][0])
                best_idx = int(indices_found[0][0])

                if best_sim > 0.85 and 0 <= best_idx < len(chunks):
                    chunks.pop(best_idx)

                    # Rebuild index
                    if chunks:
                        new_vecs = embed_batch([str(c) for c in chunks])
                        new_index = faiss.IndexFlatIP(new_vecs.shape[1])
                        new_index.add(new_vecs)
                        faiss.write_index(new_index, FAISS_PATH)
                    else:
                        new_index = faiss.IndexFlatIP(384)
                        faiss.write_index(new_index, FAISS_PATH)

                    np.save(CHUNKS_PATH, np.array(chunks, dtype=object))
                    print(f"[DEL] Removed bad answer: {question[:40]}...")

    except Exception as e:
        print(f"[WARN] Feedback learning error: {e}")


def learn_batch(qa_pairs: list[tuple[str, str]]):
    """
    Batch learn multiple Q&A pairs efficiently.
    qa_pairs = [(question, answer), ...]
    """
    try:
        with _write_lock:
            index = faiss.read_index(FAISS_PATH)
            chunks = list(np.load(CHUNKS_PATH, allow_pickle=True))

            if not _check_size_limit(len(chunks)):
                print(f"[WARN] KB at max size. Skipping batch learn.")
                return

            new_texts = []
            for q, a in qa_pairs:
                if len(a) > LEARNING_QUALITY_THRESHOLD and len(q) > LEARNING_MIN_QUESTION_LEN:
                    quality = _score_answer_quality(q, a)
                    if quality >= 0.4:
                        text = f"Question: {q.strip()}\nAnswer: {a.strip()[:500]}"
                        new_texts.append(text)

                if len(chunks) + len(new_texts) >= MAX_KNOWLEDGE_BASE_SIZE:
                    break

            if not new_texts:
                return

            # Batch embed + dedup
            new_vecs = embed_batch(new_texts)
            filtered_texts = []
            filtered_vecs = []
            for i, (text, vec) in enumerate(zip(new_texts, new_vecs)):
                vec_2d = vec.reshape(1, -1)
                if not _is_duplicate(vec_2d, index):
                    filtered_texts.append(text)
                    filtered_vecs.append(vec)

            if not filtered_texts:
                return

            all_vecs = np.vstack([v.reshape(1, -1) for v in filtered_vecs])
            index.add(all_vecs)
            chunks.extend(filtered_texts)

            faiss.write_index(index, FAISS_PATH)
            np.save(CHUNKS_PATH, np.array(chunks, dtype=object))
            print(f"[OK] Batch learned {len(filtered_texts)} items. Total: {len(chunks)}")

    except Exception as e:
        print(f"[WARN] Batch learning error: {e}")


def cleanup(min_quality: float = 0.3):
    """
    Remove low-quality learned entries from the knowledge base.
    Only removes entries matching "Question:...Answer:..." pattern.
    """
    try:
        with _write_lock:
            chunks = list(np.load(CHUNKS_PATH, allow_pickle=True))

            kept = []
            removed = 0
            for chunk in chunks:
                chunk_str = str(chunk)
                if chunk_str.startswith("Question:") and "\nAnswer:" in chunk_str:
                    parts = chunk_str.split("\nAnswer:", 1)
                    q = parts[0].replace("Question:", "").strip()
                    a = parts[1].strip() if len(parts) > 1 else ""
                    quality = _score_answer_quality(q, a)
                    if quality < min_quality:
                        removed += 1
                        continue
                kept.append(chunk)

            if removed > 0:
                new_vecs = embed_batch([str(c) for c in kept])
                dim = new_vecs.shape[1] if len(new_vecs) > 0 else 384
                new_index = faiss.IndexFlatIP(dim)
                if len(new_vecs) > 0:
                    new_index.add(new_vecs)
                faiss.write_index(new_index, FAISS_PATH)
                np.save(CHUNKS_PATH, np.array(kept, dtype=object))
                print(f"[CLEAN] Removed {removed} low-quality entries. {len(kept)} remaining.")
            else:
                print("[CLEAN] No low-quality entries found.")

    except Exception as e:
        print(f"[WARN] Cleanup error: {e}")


def get_stats() -> dict:
    """Return knowledge base stats."""
    try:
        chunks = list(np.load(CHUNKS_PATH, allow_pickle=True))
        index = faiss.read_index(FAISS_PATH)
        learned = sum(1 for c in chunks if str(c).startswith("Question:"))
        return {
            "total_chunks": len(chunks),
            "learned_chunks": learned,
            "original_chunks": len(chunks) - learned,
            "index_vectors": index.ntotal,
            "dimension": index.d,
            "max_size": MAX_KNOWLEDGE_BASE_SIZE,
        }
    except Exception:
        return {
            "total_chunks": 0, "learned_chunks": 0,
            "original_chunks": 0, "index_vectors": 0,
            "max_size": MAX_KNOWLEDGE_BASE_SIZE,
        }