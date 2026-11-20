import math
from collections import Counter


def confidence_score(context, question, threshold=0.4):
    """
    Multi-signal confidence scoring.
    Returns a float 0.0–1.0 instead of a boolean.
    Uses word overlap, n-gram matching, and TF-IDF-style weighting.
    """
    if not context or len(context.strip()) < 20:
        return 0.0

    context_lower = context.lower()
    question_lower = question.lower()

    # Stop words to ignore
    stop_words = {
        "what", "is", "are", "the", "a", "an", "how", "when",
        "where", "who", "which", "tell", "me", "about", "give",
        "my", "your", "and", "or", "in", "of", "to", "for",
        "do", "does", "can", "could", "would", "should", "please",
        "this", "that", "it", "be", "have", "has", "was", "were",
        "will", "with", "from", "at", "by", "on", "any", "all"
    }

    # ── Signal 1: Keyword overlap ──
    q_words = [w for w in question_lower.split() if w not in stop_words and len(w) > 2]
    if not q_words:
        return 0.0

    ctx_words = set(context_lower.split())
    q_word_set = set(q_words)
    matches = q_word_set & ctx_words
    word_ratio = len(matches) / len(q_word_set) if q_word_set else 0.0

    # ── Signal 2: Partial / stemming matches ──
    partial_matches = sum(
        1 for qw in q_word_set
        if any(qw in cw or cw in qw for cw in ctx_words if len(cw) > 3)
    )
    partial_ratio = partial_matches / len(q_word_set) if q_word_set else 0.0

    # ── Signal 3: N-gram matching (bigrams and trigrams) ──
    def get_ngrams(text, n):
        words = [w for w in text.split() if w not in stop_words and len(w) > 2]
        return [" ".join(words[i:i+n]) for i in range(len(words) - n + 1)]

    bigram_score = 0.0
    q_bigrams = get_ngrams(question_lower, 2)
    if q_bigrams:
        ctx_text = context_lower
        bigram_hits = sum(1 for bg in q_bigrams if bg in ctx_text)
        bigram_score = bigram_hits / len(q_bigrams)

    trigram_score = 0.0
    q_trigrams = get_ngrams(question_lower, 3)
    if q_trigrams:
        trigram_hits = sum(1 for tg in q_trigrams if tg in context_lower)
        trigram_score = trigram_hits / len(q_trigrams)

    # ── Signal 4: TF-IDF-style importance weighting ──
    ctx_word_freq = Counter(context_lower.split())
    total_ctx_words = len(context_lower.split())
    tfidf_score = 0.0
    if q_words and total_ctx_words > 0:
        for qw in q_words:
            tf = ctx_word_freq.get(qw, 0) / total_ctx_words
            # IDF approximation: rare words in context are more important
            idf = math.log(1 + total_ctx_words / (1 + ctx_word_freq.get(qw, 0)))
            tfidf_score += tf * idf
        tfidf_score = min(tfidf_score / len(q_words) * 10, 1.0)  # normalize

    # ── Signal 5: Context length quality ──
    length_bonus = min(len(context.strip()) / 500, 1.0) * 0.1

    # ── Weighted combination ──
    final_score = (
        word_ratio * 0.30 +
        partial_ratio * 0.20 +
        bigram_score * 0.20 +
        trigram_score * 0.10 +
        tfidf_score * 0.15 +
        length_bonus * 0.05
    )

    return min(round(final_score, 3), 1.0)


def is_confident(context, question, threshold=0.25):
    """
    Backward-compatible boolean check.
    Uses the new graduated scoring under the hood.
    """
    return confidence_score(context, question) >= threshold