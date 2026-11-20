"""
rag_engine/pipeline.py — Main RAG pipeline with query caching,
intelligent query classification, quality validation, web search fallback,
and clean error boundaries.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import re
from hashlib import md5

import rag_engine.retriever as retriever_module
from rag_engine.external_router import ask_external
from rag_engine.confidence import confidence_score
from rag_engine.web_search import web_search, format_links_for_response, get_tec_quick_links
from database.db import store_knowledge, search_knowledge, get_best_answer
from self_learning.learner import learn
from utils.config import MAX_CONTEXT_CHARS, MAX_HISTORY, QUERY_CACHE_TTL

# ── Conversation history (per-process; cleared between sessions) ──
conversation_history: list[dict] = []

# ── In-memory query cache: {hash: (answer, timestamp)} ──
_query_cache: dict[str, tuple[str, float]] = {}
_QUERY_CACHE_MAX = 256


# ─────────────────────────────────────────────────────────────────
# Query Classification — avoid wasting LLM tokens on non-college Qs
# ─────────────────────────────────────────────────────────────────
_COLLEGE_KEYWORDS = frozenset({
    "college", "tec", "thangavelu", "engineering", "karapakkam", "chennai",
    "exam", "syllabus", "course", "semester", "subject", "marks", "grade",
    "cgpa", "attendance", "faculty", "professor", "hod", "teacher", "staff",
    "department", "cse", "aids", "it", "ece", "eee", "mech", "civil",
    "fee", "fees", "admission", "scholarship", "hostel", "library",
    "canteen", "placement", "internship", "company", "salary", "package",
    "event", "fest", "seminar", "workshop", "conference", "cultural",
    "sports", "campus", "lab", "principal", "chairman", "chairperson",
    "dean", "result", "timetable", "schedule", "holiday", "bus", "route",
    "nba", "naac", "autonomous", "affiliated", "anna university",
    "timing", "timings", "hours", "working", "transport", "transportation",
    "website", "email", "contact", "phone", "address", "location", "map",
    "omr", "sholinganallur", "tambaram", "velachery", "perungudi",
    "parking", "wifi", "internet", "canteen", "food", "mess",
    "mba", "mca", "btec", "mtech", "btech",
    "accreditation", "aicte", "trust", "ponniamman",
    "warden", "medical", "infirmary", "security",
    # Anna University & Academic terms
    "anna", "university", "regulation", "r2021", "cbcs", "obe",
    "tnea", "tancet", "counseling", "counselling", "code", "1319",
    "grading", "gpa", "revaluation", "arrear", "supplementary",
    "credit", "internal", "external", "cia", "end semester",
    "convocation", "degree", "certificate", "lateral", "entry",
    "intake", "seats", "quota", "government", "management",
    "iso", "accredited", "ranking", "cutoff", "cut off",
    "nss", "yrc", "ieee", "csi", "iste", "club", "association",
    "alumni", "research", "nptel", "e-learning",
})

_GREETING_PATTERNS = re.compile(
    r"^(hi|hello|hey|good\s*(morning|afternoon|evening)|thanks?|thank\s*you|bye|ok)[\s!?.]*$",
    re.IGNORECASE,
)

_INSTANT_ANSWERS: dict[str, str] = {
    "chairman": "The Chairman of the Governing Council is **Mr. K.V. Thangka Balu**.\n\n📌 **Quick Links:**\n- [🌐 TEC Official Website](http://www.thangavelu.edu.in)\n- [📧 Email Admin](mailto:admin@thangavelu.edu.in)",
    "chairperson": "The Chairperson & Correspondent is **Dr. Jayanthi Thangabalu**.\n\n📌 **Quick Links:**\n- [🌐 TEC Official Website](http://www.thangavelu.edu.in)\n- [📧 Email Admin](mailto:admin@thangavelu.edu.in)",
    "college name": "**Thangavelu Engineering College (TEC)**, located at Karapakkam, Chennai - 600 097.\n\n📌 **Quick Links:**\n- [🌐 TEC Official Website](http://www.thangavelu.edu.in)\n- [📍 View on Google Maps](https://www.google.com/maps/place/Thangavelu+Engineering+College)\n- 📞 Phone: 044-2952 1952",
    "website": "The official website of Thangavelu Engineering College is:\n\n🌐 **[www.thangavelu.edu.in](http://www.thangavelu.edu.in)**\n\nYou can also reach the college at:\n- 📧 Admin: [admin@thangavelu.edu.in](mailto:admin@thangavelu.edu.in)\n- 📧 Admissions: [admission@thangavelu.edu.in](mailto:admission@thangavelu.edu.in)\n- 📞 Phone: 044-2952 1952 | +91 98411 14834",
    "email": "You can contact Thangavelu Engineering College via email:\n\n- 📧 **Admin:** [admin@thangavelu.edu.in](mailto:admin@thangavelu.edu.in)\n- 📧 **Admissions:** [admission@thangavelu.edu.in](mailto:admission@thangavelu.edu.in)\n- 📞 **Phone:** 044-2952 1952, +91 98411 14834\n- 🌐 **Website:** [www.thangavelu.edu.in](http://www.thangavelu.edu.in)",
    "contact": "**Thangavelu Engineering College Contact Information:**\n\n- 📞 **Phone:** 044-2952 1952, +91 98411 14834\n- 📧 **Admin Email:** [admin@thangavelu.edu.in](mailto:admin@thangavelu.edu.in)\n- 📧 **Admission Email:** [admission@thangavelu.edu.in](mailto:admission@thangavelu.edu.in)\n- 📞 **Admission Helpline:** 98411 14834, 87786 39092, 89398 75566\n- 🌐 **Website:** [www.thangavelu.edu.in](http://www.thangavelu.edu.in)\n- 📍 **Address:** Rajiv Gandhi Salai (OMR), Karapakkam, Chennai – 600 097",
    "timing": "**College Timings:**\n\n- ⏰ **Working Hours:** 8:00 AM to 4:00 PM (Mon–Sat)\n- 📚 **Library:** 8:00 AM to 6:00 PM\n- 🍽️ **Canteen:** 7:30 AM to 5:00 PM\n- 🏢 **Office:** 8:30 AM to 5:00 PM\n\n📌 [🌐 Visit Official Website](http://www.thangavelu.edu.in)",
    "location": "**TEC Location:**\n\nRajiv Gandhi Salai (OMR), Karapakkam, Chennai – 600 097\n\n📍 [View on Google Maps](https://www.google.com/maps/place/Thangavelu+Engineering+College)\n\n**Distances:** Sholinganallur: 1 KM | Tambaram: 10 KM | TIDEL Park: 6 KM | Airport: 18 KM",
    "tnea code": "The TNEA Counseling Code for Thangavelu Engineering College is **1319**.\n\n📌 **Admission Links:**\n- [🌐 TNEA Online Portal](https://tneaonline.org)\n- [📧 Admission Email](mailto:admission@thangavelu.edu.in)\n- 📞 Admission Helpline: 98411 14834, 87786 39092\n- [🌐 TEC Enquiry](https://www.thangavelu.edu.in/enquiry.html)",
    "counseling code": "The TNEA Counseling Code for Thangavelu Engineering College is **1319**.\n\n📌 **Admission Links:**\n- [🌐 TNEA Online Portal](https://tneaonline.org)\n- [📧 Admission Email](mailto:admission@thangavelu.edu.in)\n- 📞 Admission Helpline: 98411 14834, 87786 39092",
    "anna university": "**Thangavelu Engineering College** is permanently affiliated to **Anna University, Chennai**.\n\n**Key Details:**\n- 📋 **TNEA Code:** 1319\n- 📖 **Regulation:** Anna University R2021 (CBCS + OBE)\n- 🎓 **Degrees:** All issued by Anna University\n- 📝 **Exams:** Conducted by Anna University\n- 📊 **Grading:** 10-point CGPA system\n\n📌 **Quick Links:**\n- [🌐 Anna University](https://www.annauniv.edu)\n- [📊 Check Results](https://www.annauniv.edu/studentscorner)\n- [🌐 TEC Website](http://www.thangavelu.edu.in)",
    "regulation": "TEC follows **Anna University Regulation 2021 (R2021)** based on CBCS and OBE.\n\n**Exam Pattern:**\n- 📝 Theory: CIA (40) + End-Sem (60) = 100 marks\n- 🔬 Lab: CIA (60) + End-Sem (40) = 100 marks\n- 📊 Grading: O (10 pts), A+ (9), A (8), B+ (7), B (6), C (5), RA (Fail)\n- 🎯 Min CGPA: 5.0 for degree\n\n📌 [🌐 Anna University](https://www.annauniv.edu)",
    "grading": "**Anna University Grading System (R2021):**\n\n| Grade | Points | Marks |\n|-------|--------|-------|\n| O | 10 | 91-100 |\n| A+ | 9 | 81-90 |\n| A | 8 | 71-80 |\n| B+ | 7 | 61-70 |\n| B | 6 | 56-60 |\n| C | 5 | 50-55 |\n| RA | 0 | Below 50 |\n\n**CGPA Formula:** CGPA = Σ(Credit × Grade Point) / Σ(Credits)\n\n📌 [📊 Check Results](https://www.annauniv.edu/studentscorner)",
    "result": "**Check Anna University Exam Results:**\n\n🌐 **Results Portal:** [Anna University Student Corner](https://www.annauniv.edu/studentscorner)\n\n- Use your **Register Number** to check results\n- Revaluation available within **15 days** of result publication\n- Contact **Examination Cell** at TEC for assistance\n- 📞 Phone: 044-2952 1952",
    "intake": "**TEC Total Intake: ~642 seats**\n\n**UG Programs (~540 seats):**\n- CSE: 120 | ECE: 60 | EEE: 60 | ME: 60\n- Civil: 60 | E&I: 60 | IT: 60 | AIDS: 60\n\n**PG Programs (~192 seats):**\n- M.E. CSE/Comm/CAD/PE&D: 18 each\n- MBA: 60 | MCA: 60\n\n📌 [📧 Admission](mailto:admission@thangavelu.edu.in) | 📞 98411 14834",
}


def _is_college_related(question: str) -> bool:
    """Lightweight keyword check — returns True if likely college-related."""
    q = question.lower()
    return any(kw in q for kw in _COLLEGE_KEYWORDS)


def _check_instant_answer(question: str) -> str | None:
    """Return a cached instant answer for very common queries."""
    q = question.lower().strip()
    for trigger, answer in _INSTANT_ANSWERS.items():
        if trigger in q:
            return answer
    return None


def _is_greeting(question: str) -> bool:
    return bool(_GREETING_PATTERNS.match(question.strip()))


# ─────────────────────────────────────────────────────────────────
# Query cache helpers
# ─────────────────────────────────────────────────────────────────
def _cache_key(question: str) -> str:
    return md5(question.strip().lower().encode()).hexdigest()


def _get_cached_answer(question: str) -> str | None:
    """Return answer if it's in the time-bounded cache."""
    key = _cache_key(question)
    entry = _query_cache.get(key)
    if entry:
        answer, ts = entry
        if time.time() - ts < QUERY_CACHE_TTL:
            return answer
        del _query_cache[key]          # expired
    return None


def _set_cached_answer(question: str, answer: str):
    """Store answer in the time-bounded cache."""
    if len(_query_cache) >= _QUERY_CACHE_MAX:
        # Evict oldest quarter
        items = sorted(_query_cache.items(), key=lambda x: x[1][1])
        for k, _ in items[: len(items) // 4]:
            del _query_cache[k]
    _query_cache[_cache_key(question)] = (answer, time.time())


# ─────────────────────────────────────────────────────────────────
# Answer quality validation
# ─────────────────────────────────────────────────────────────────
_BAD_ANSWER_SIGNALS = [
    "i don't know", "i cannot", "i'm not sure", "as an ai",
    "i do not have", "unavailable", "try again later",
]


def _is_bad_answer(answer: str) -> bool:
    """Check if an answer has multiple bad signals indicating low quality."""
    if not answer or len(answer.strip()) < 10:
        return True
    lower = answer.lower()
    bad_hits = sum(1 for s in _BAD_ANSWER_SIGNALS if s in lower)
    return bad_hits >= 2 and len(answer) < 100


def _validate_answer(answer: str, question: str) -> str:
    """
    Post-generation quality check.  If the answer looks bad, return a
    polite fallback instead of garbage.
    """
    if not answer or len(answer.strip()) < 10:
        return (
            "I don't have enough information to answer that right now. "
            "Please try rephrasing or contact the college office."
        )

    lower = answer.lower()
    # Count bad signals
    bad_hits = sum(1 for s in _BAD_ANSWER_SIGNALS if s in lower)
    if bad_hits >= 2 and len(answer) < 100:
        return (
            "I couldn't find a reliable answer for that. "
            "Please contact the college office for accurate details."
        )

    return answer


def _append_links_to_answer(answer: str, question: str, searched_web: bool = False, search_data: dict = None) -> str:
    """
    Append relevant TEC links to the answer based on the question context.
    If web search was performed, include search results too.
    """
    tec_links = get_tec_quick_links(question)
    search_results = search_data.get("search_results", []) if search_data else []

    link_footer = format_links_for_response(
        tec_links=tec_links,
        search_results=search_results if searched_web else None,
    )

    if link_footer:
        return answer + link_footer
    return answer


# ─────────────────────────────────────────────────────────────────
# Web search fallback
# ─────────────────────────────────────────────────────────────────
def _try_web_search(question: str, original_answer: str = "") -> tuple[str, dict]:
    """
    Perform web search when RAG confidence is too low.
    Returns (enhanced_answer, search_data).
    """
    try:
        print(f"[WEB] Searching online for: {question[:50]}...")
        search_data = web_search(question, include_tec_links=True)

        search_context = search_data.get("search_summary", "")
        if search_context:
            print(f"[WEB] Found {len(search_data.get('search_results', []))} results")
        else:
            print("[WEB] No search results found")

        return search_context, search_data

    except Exception as e:
        print(f"[WARN] Web search failed: {e}")
        return "", {}


# ─────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────
def ask(question: str) -> str:
    """
    Main pipeline:  Classify → Cache → Retrieve → Score → Generate → Web Search Fallback → Validate → Learn.
    """
    global conversation_history

    try:
        question = question.strip()
        if not question:
            return "Please enter a question."

        # ── Step 0a: Greetings — respond instantly ──
        if _is_greeting(question):
            return "Hello! 👋 I'm the TEC College Assistant. How can I help you today?"

        # ── Step 0b: Instant answers for ultra-common queries ──
        instant = _check_instant_answer(question)
        if instant:
            _append_history(question, instant)
            return instant

        # ── Step 0c: In-memory query cache (TTL-bounded) ──
        cached = _get_cached_answer(question)
        if cached:
            print(f"[CACHE] Memory cache hit: {question[:40]}...")
            _append_history(question, cached)
            return cached

        # ── Step 0d: DB cache hit (high-quality previous answer) ──
        db_cached = get_best_answer(question, min_quality=0.7)
        if db_cached:
            answer, quality = db_cached
            print(f"[CACHE] DB cache hit (quality={quality:.2f}): {question[:40]}...")
            _append_history(question, answer)
            _set_cached_answer(question, answer)
            return answer

        # ── Step 1: Classify — skip LLM for clearly non-college Qs ──
        college_related = _is_college_related(question)

        # ── Step 2: FAISS retrieval ──
        results, best_score = retriever_module.retrieve(question, k=8)
        rag_contexts = [chunk for chunk, _ in results]

        # ── Step 3: DB knowledge retrieval ──
        db_results = search_knowledge(question, limit=3)
        db_context = " ".join(db_results) if db_results else ""

        # ── Step 4: Assemble context with clear sections ──
        full_context = ""
        if db_context:
            full_context += f"[LEARNED FROM PREVIOUS INTERACTIONS]\n{db_context}\n\n"
        if rag_contexts:
            rag_text = "\n---\n".join(rag_contexts)
            full_context += f"[COLLEGE KNOWLEDGE BASE]\n{rag_text}"
        full_context = full_context.strip()[:MAX_CONTEXT_CHARS]

        # If not college-related AND no context found, try web search for extra context
        if not college_related and not full_context:
            web_context, search_data = _try_web_search(question)
            if web_context:
                full_context = f"[WEB SEARCH RESULTS]\n{web_context}"
            # No redirect — let the LLM answer general academic questions directly

        # ── Step 5: Compute RAG confidence ──
        conf = confidence_score(full_context, question)
        print(
            f"[RAG] Score: {best_score:.3f} | Confidence: {conf:.3f} | "
            f"Context: {len(full_context)} chars | College: {college_related}"
        )

        # ── Step 5b: If confidence is very low, supplement with web search ──
        searched_web = False
        search_data = {}
        if conf < 0.2 and college_related:
            web_context, search_data = _try_web_search(question)
            if web_context:
                full_context += f"\n\n[WEB SEARCH RESULTS]\n{web_context}"
                full_context = full_context[:MAX_CONTEXT_CHARS + 1000]  # allow extra for web results
                searched_web = True
                # Recompute confidence with enriched context
                conf = confidence_score(full_context, question)
                print(f"[WEB] Enriched confidence: {conf:.3f}")

        # ── Step 6: Generate answer via LLM ──
        answer = ask_external(
            question=question,
            context=full_context,
            history=conversation_history,
            confidence=conf,
        )

        # ── Step 7: Validate answer quality ──
        answer = _validate_answer(answer, question)

        # ── Step 7b: If answer is still bad after validation, try web search ──
        if _is_bad_answer(answer) and not searched_web:
            web_context, search_data = _try_web_search(question)
            if web_context:
                enriched_context = full_context + f"\n\n[WEB SEARCH RESULTS]\n{web_context}"
                answer = ask_external(
                    question=question,
                    context=enriched_context[:MAX_CONTEXT_CHARS + 1000],
                    history=conversation_history,
                    confidence=conf,
                )
                answer = _validate_answer(answer, question)
                searched_web = True

        # ── Step 7c: Append relevant links to the answer ──
        answer = _append_links_to_answer(answer, question, searched_web, search_data)

        # ── Step 8: Update conversation history ──
        _append_history(question, answer)

        # ── Step 9: Store + learn (non-blocking-safe) ──
        store_knowledge(question, answer, "ai", score=conf)
        learn(question, answer)
        retriever_module.reload_index()

        # ── Step 10: Cache the result ──
        _set_cached_answer(question, answer)

        return answer

    except Exception as e:
        print(f"[ERR] Pipeline error: {e}")
        # Fallback: try LLM without context, with links
        try:
            answer = ask_external(question, history=conversation_history)
            tec_links = get_tec_quick_links(question)
            link_footer = format_links_for_response(tec_links=tec_links)
            return answer + link_footer
        except Exception:
            return (
                "Sorry, an error occurred. Please try again or contact the college directly:\n\n"
                "📞 Phone: 044-2952 1952\n"
                "📧 Email: [admin@thangavelu.edu.in](mailto:admin@thangavelu.edu.in)\n"
                "🌐 Website: [www.thangavelu.edu.in](http://www.thangavelu.edu.in)"
            )


# ─────────────────────────────────────────────────────────────────
# History helpers
# ─────────────────────────────────────────────────────────────────
def _append_history(question: str, answer: str):
    """Append to conversation history with bounded size."""
    global conversation_history
    conversation_history.append({"role": "user", "content": question})
    conversation_history.append({"role": "assistant", "content": answer})
    if len(conversation_history) > MAX_HISTORY:
        conversation_history = conversation_history[-MAX_HISTORY:]


def clear_history():
    """Clear conversation history."""
    global conversation_history
    conversation_history = []
    # Also clear the in-memory query cache on session reset
    _query_cache.clear()


def get_history_length() -> int:
    """Return current conversation history length."""
    return len(conversation_history)