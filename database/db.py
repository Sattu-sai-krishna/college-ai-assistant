import sqlite3
import os
import threading

os.makedirs("database", exist_ok=True)

# ── Thread-safe connection factory ──
_local = threading.local()

def _get_conn():
    """Get a thread-local database connection."""
    if not hasattr(_local, "conn") or _local.conn is None:
        _local.conn = sqlite3.connect(
            "database/knowledge.db",
            check_same_thread=False
        )
        _local.conn.execute("PRAGMA journal_mode=WAL")  # better concurrent access
    return _local.conn

def _get_cursor():
    return _get_conn().cursor()


# ── Create tables (run once at import) ──
def _init_db():
    conn = _get_conn()
    cursor = conn.cursor()

    # Step 1: Create base tables (without new columns — for compatibility)
    cursor.executescript("""
    CREATE TABLE IF NOT EXISTS knowledge (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        question TEXT NOT NULL,
        answer TEXT NOT NULL,
        source TEXT DEFAULT 'ai',
        score REAL DEFAULT 0.0,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        roll TEXT,
        created DATETIME DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        question TEXT NOT NULL,
        answer TEXT NOT NULL,
        rating TEXT NOT NULL,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    );
    """)
    conn.commit()

    # Step 2: Migrate — add new columns to existing tables
    for col, typedef in [
        ("score", "REAL DEFAULT 0.0"),
        ("quality", "REAL DEFAULT 0.5"),
        ("feedback_up", "INTEGER DEFAULT 0"),
        ("feedback_down", "INTEGER DEFAULT 0"),
        ("category", "TEXT DEFAULT 'general'"),
    ]:
        try:
            cursor.execute(f"ALTER TABLE knowledge ADD COLUMN {col} {typedef}")
            conn.commit()
        except sqlite3.OperationalError:
            pass

    # Step 3: Create indexes (now all columns exist)
    for idx_sql in [
        "CREATE INDEX IF NOT EXISTS idx_question ON knowledge(question)",
        "CREATE INDEX IF NOT EXISTS idx_quality ON knowledge(quality)",
        "CREATE INDEX IF NOT EXISTS idx_feedback_question ON feedback(question)",
    ]:
        try:
            cursor.execute(idx_sql)
            conn.commit()
        except sqlite3.OperationalError:
            pass

_init_db()


# ── Categorize questions ──
def _categorize(question):
    """Auto-categorize a question based on keywords."""
    q = question.lower()
    categories = {
        "academic": ["exam", "syllabus", "course", "subject", "semester", "marks", "grade", "CGP", "attendance"],
        "admin": ["fee", "admission", "scholarship", "hostel", "library", "canteen", "timing", "holiday"],
        "placement": ["placement", "internship", "company", "salary", "package", "recruit", "interview"],
        "faculty": ["faculty", "professor", "hod", "teacher", "staff", "department"],
        "events": ["event", "fest", "seminar", "workshop", "conference", "cultural", "sports"],
    }
    for cat, keywords in categories.items():
        if any(kw in q for kw in keywords):
            return cat
    return "general"


# ── Store knowledge (with quality check + debug) ──
def store_knowledge(question, answer, source="ai", score=0.0):
    """Store Q&A with quality scoring and duplicate prevention."""
    try:
        q = str(question).strip()[:500]
        a = str(answer).strip()[:2000]

        # Skip bad data
        if not q or not a or len(a) < 10:
            return

        cursor = _get_cursor()
        conn = _get_conn()

        # Avoid duplicate questions
        cursor.execute(
            "SELECT id FROM knowledge WHERE LOWER(question)=LOWER(?) LIMIT 1",
            (q,)
        )
        if cursor.fetchone():
            return

        # Calculate initial quality score
        quality = _calculate_quality(q, a)
        category = _categorize(q)

        cursor.execute(
            "INSERT INTO knowledge (question, answer, source, score, quality, category) VALUES (?, ?, ?, ?, ?, ?)",
            (q, a, source, float(score), quality, category)
        )
        conn.commit()

    except Exception as e:
        print(f"DB store error: {e}")


def _calculate_quality(question, answer):
    """
    Score answer quality 0.0–1.0 based on multiple signals.
    Higher quality answers are prioritized in search.
    """
    score = 0.5  # base score

    # Length bonus (longer answers tend to be more helpful)
    if len(answer) > 100:
        score += 0.1
    if len(answer) > 300:
        score += 0.1

    # Formatting bonus (structured answers are better)
    if any(marker in answer for marker in ["•", "-", "1.", "**", "|"]):
        score += 0.1

    # Penalize generic/error responses
    bad_phrases = ["i don't know", "sorry", "error", "unavailable", "try again", "cannot"]
    if any(bp in answer.lower() for bp in bad_phrases):
        score -= 0.3

    # Relevance: question keywords appear in answer
    q_words = set(question.lower().split())
    a_words = set(answer.lower().split())
    overlap = len(q_words & a_words) / max(len(q_words), 1)
    score += overlap * 0.2

    return max(0.0, min(1.0, round(score, 2)))


# ── Search knowledge (improved matching) ──
def search_knowledge(query, limit=3):
    """Search knowledge base with keyword matching, ordered by quality."""
    try:
        query = query.lower().strip()
        keywords = [w for w in query.split() if len(w) > 3]
        if not keywords:
            return []

        cursor = _get_cursor()

        conditions = " OR ".join(["LOWER(question) LIKE ?" for _ in keywords])
        params = [f"%{kw}%" for kw in keywords]

        cursor.execute(
            f"""
            SELECT answer, quality, feedback_up, feedback_down
            FROM knowledge
            WHERE ({conditions})
            AND quality > 0.3
            ORDER BY (quality + feedback_up * 0.1 - feedback_down * 0.15) DESC, id DESC
            LIMIT ?
            """,
            params + [limit]
        )

        return [row[0] for row in cursor.fetchall()]

    except Exception as e:
        print(f"DB search error: {e}")
        return []


# ── Get best answer (for cache hits) ──
def get_best_answer(question, min_quality=0.6):
    """
    Find the highest-quality answer for a nearly identical question.
    Returns (answer, quality) or None.
    """
    try:
        cursor = _get_cursor()
        q = question.lower().strip()

        cursor.execute(
            """
            SELECT answer, quality, feedback_up, feedback_down
            FROM knowledge
            WHERE LOWER(question) = ?
            AND quality >= ?
            AND feedback_down < 2
            ORDER BY quality DESC
            LIMIT 1
            """,
            (q, min_quality)
        )
        row = cursor.fetchone()
        if row:
            return row[0], row[1]
        return None

    except Exception as e:
        print(f"DB best answer error: {e}")
        return None


# ── Feedback ──
def store_feedback(question, answer, rating):
    """Store user feedback (up/down) and update knowledge quality."""
    try:
        cursor = _get_cursor()
        conn = _get_conn()

        # Store feedback record
        cursor.execute(
            "INSERT INTO feedback (question, answer, rating) VALUES (?, ?, ?)",
            (question[:500], answer[:2000], rating)
        )

        # Update knowledge entry scores
        if rating == "up":
            cursor.execute(
                "UPDATE knowledge SET feedback_up = feedback_up + 1, quality = MIN(quality + 0.1, 1.0) WHERE LOWER(question) = LOWER(?)",
                (question[:500],)
            )
        elif rating == "down":
            cursor.execute(
                "UPDATE knowledge SET feedback_down = feedback_down + 1, quality = MAX(quality - 0.15, 0.0) WHERE LOWER(question) = LOWER(?)",
                (question[:500],)
            )

        conn.commit()
        print(f"[FEEDBACK] Stored: {rating} for '{question[:40]}...'")

    except Exception as e:
        print(f"Feedback store error: {e}")


# ── Stats ──
def get_stats():
    """Return knowledge base statistics."""
    try:
        cursor = _get_cursor()

        cursor.execute("SELECT COUNT(*) FROM knowledge")
        total = cursor.fetchone()[0]

        cursor.execute(
            "SELECT COUNT(*) FROM knowledge WHERE timestamp > datetime('now', '-1 day')"
        )
        today = cursor.fetchone()[0]

        cursor.execute("SELECT AVG(quality) FROM knowledge")
        avg_quality = cursor.fetchone()[0] or 0

        cursor.execute("SELECT COUNT(*) FROM feedback")
        total_feedback = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM feedback WHERE rating='up'")
        positive = cursor.fetchone()[0]

        return {
            "total": total,
            "today": today,
            "avg_quality": round(avg_quality, 2),
            "total_feedback": total_feedback,
            "positive_feedback": positive,
        }
    except Exception:
        return {"total": 0, "today": 0, "avg_quality": 0, "total_feedback": 0, "positive_feedback": 0}