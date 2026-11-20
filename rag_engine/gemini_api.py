import os
import sys
import warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Suppress deprecation notice
warnings.filterwarnings("ignore", category=FutureWarning)

from utils.config import GEMINI_API_KEY, GEMINI_MODEL

_model = None


def _get_model():
    """Create the Gemini model lazily so Groq-only setups can still start."""
    global _model
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not configured")
    try:
        import google.generativeai as genai
    except ImportError as exc:
        raise RuntimeError(
            "google-generativeai is not installed. Run: pip install -r backend/requirements.txt"
        ) from exc
    genai.configure(api_key=GEMINI_API_KEY)
    if _model is None:
        _model = genai.GenerativeModel(GEMINI_MODEL)
    return _model

def ask_gemini_chat(messages):
    try:
        prompt_parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "user":
                prompt_parts.append(f"User: {content}")
            elif role == "assistant":
                prompt_parts.append(f"Assistant: {content}")
        prompt_parts.append("Assistant:")
        full_prompt = "\n\n".join(prompt_parts)
        response = _get_model().generate_content(full_prompt)
        return response.text.strip()
    except Exception as e:
        print(f"Gemini error: {e}")
        return "Gemini unavailable. Please try again."

def ask_gemini(question, context=""):
    return ask_gemini_chat([{"role": "user", "content": question}])
