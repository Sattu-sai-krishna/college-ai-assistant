"""
rag_engine/notes_generator.py — AI-powered Notes Generator.
Generates structured, exam-ready notes on any topic using Groq (primary)
with Gemini fallback.
"""
from datetime import datetime
from rag_engine.groq_api import ask_groq_chat
from rag_engine.gemini_api import ask_gemini_chat


def _get_notes_system_prompt() -> str:
    """Build a system prompt optimized for generating structured study notes."""
    today = datetime.now().strftime("%B %d, %Y")

    return f"""You are an expert academic tutor and note-maker for college students.
Your task is to generate **comprehensive, well-structured, exam-ready study notes** on the given topic.

TODAY'S DATE: {today}

FORMAT RULES:
1. Start with a clear **title** of the topic.
2. Include a brief **Introduction / Definition** section.
3. Break the content into **logical sections** with clear headings (##, ###).
4. Use **bullet points** for key points and concise explanations.
5. Include **key terms / definitions** — highlight important terms in **bold**.
6. Add **examples** wherever relevant to clarify concepts.
7. Include **diagrams descriptions** or **tables** if they help explain the topic.
8. Add a **Summary / Key Takeaways** section at the end.
9. If applicable, include **common exam questions** on this topic.
10. Use markdown formatting for readability: bold, italic, code blocks, tables, lists.

QUALITY GUIDELINES:
- Be thorough but concise — cover all important aspects without unnecessary padding.
- Use simple, clear language suitable for undergraduate students.
- Ensure factual accuracy — do NOT make up information.
- If the topic is a programming concept, include code snippets with explanations.
- If the topic is a mathematical concept, include formulas and step-by-step examples.
- Structure notes so they can be directly used for exam revision.

IMPORTANT: Generate ONLY the notes content. Do not add disclaimers or meta-commentary."""


def generate_notes(topic: str, detail_level: str = "detailed") -> str:
    """
    Generate structured study notes on a given topic.

    Args:
        topic: The subject/topic to generate notes on.
        detail_level: 'brief', 'detailed', or 'comprehensive'.

    Returns:
        Formatted markdown notes string.
    """
    if not topic or len(topic.strip()) < 2:
        return "Please provide a valid topic to generate notes on."

    detail_instructions = {
        "brief": "Keep the notes concise — cover only the most essential points in 300-500 words.",
        "detailed": "Provide detailed notes covering all important aspects in 800-1200 words.",
        "comprehensive": "Generate comprehensive, in-depth notes covering every aspect of the topic in 1500-2500 words. Include advanced concepts, edge cases, and real-world applications.",
    }

    detail_hint = detail_instructions.get(detail_level, detail_instructions["detailed"])

    sai_context = ""
    if any(k in topic.lower() for k in ["sai", "portfolio", "resume", "developer", "creator", "engineer"]):
        sai_context = """
VERIFIED DEVELOPER PROFILE FOR DOCUMENT GENERATION:
- Candidate Name: Sattu Sai Krishna
- Title: AI Engineer · Generative AI Developer | Python Software Developer
- Phone: +91 7338967742 | Email: sattu8004@gmail.com | Location: Chennai, Tamil Nadu, India
- Degree: B.Tech in Artificial Intelligence & Data Science, Thangavelu Engineering College (2022-2026), CGPA: 8.0 / 10.0
- Core Competencies: Agentic RAG, LangGraph, FAISS, ChromaDB, Faster-Whisper, Groq LPU, Google Gemini API, PyTorch, Scikit-learn, FastAPI, Django, Flask, WebSockets, Docker
- Featured Systems:
  1. Enterprise Multimodal Agentic Copilot & Knowledge System (FastAPI, LangGraph CRAG, Groq <1.2s, Ragas 94.2% Faithfulness, Docker)
  2. Autonomous Voice & Workflow Automation Agent (JARVIS) (91% intent accuracy, <1.8s latency, WebSockets)
  3. Machine Learning Predictive Analytics Engine (92% prediction accuracy, Scikit-learn, FastAPI, PostgreSQL)
  4. Employee & Intern Attendance Management System (Django, Flask microservice, JWT, automated leave balance tracking)
- Certifications: Full Stack Development (QSpider Institute, 2026), AI & Deep Learning Foundations (Infosys Springboard, 2026)
"""

    messages = [
        {"role": "system", "content": _get_notes_system_prompt()},
        {
            "role": "user",
            "content": (
                f"Generate {detail_level} structured document/notes on the following topic:\n\n"
                f"**Topic:** {topic}\n\n"
                f"{detail_hint}\n\n"
                f"{sai_context}\n"
                f"Structure the document cleanly with an Executive Summary, Technical Architecture, Core Implementations, and Key Takeaways."
            ),
        },
    ]

    # Try Groq first, fallback to Gemini
    try:
        print(f"[NOTES] Generating {detail_level} notes via Groq: {topic[:50]}...")
        result = ask_groq_chat(messages)
        print(f"[NOTES] Generated {len(result)} chars via Groq")
        return result
    except Exception as e:
        print(f"[WARN] Groq failed for notes ({e}), switching to Gemini...")
        try:
            result = ask_gemini_chat(messages)
            print(f"[NOTES] Generated {len(result)} chars via Gemini")
            return result
        except Exception as e2:
            print(f"[ERR] Gemini also failed for notes: {e2}")
            return (
                "⚠ Sorry, I couldn't generate notes right now. "
                "Both AI services are temporarily unavailable. Please try again in a moment."
            )
