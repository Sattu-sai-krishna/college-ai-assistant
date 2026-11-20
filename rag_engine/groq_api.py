"""
rag_engine/groq_api.py — Groq LLM integration with automatic model discovery and fallback.
"""
from groq import Groq
from utils.config import GROQ_API_KEY, GROQ_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS

_client: Groq | None = None


def _get_client() -> Groq:
    """Create the Groq client lazily so app startup does not fail without a key."""
    global _client
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not configured")
    if _client is None:
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


def _list_active_models() -> list[str]:
    """Fetch all models currently accessible with this Groq API key."""
    try:
        models = _get_client().models.list()
        return [m.id for m in models.data]
    except Exception as e:
        print(f"[GROQ] Failed to fetch models list: {e}")
        return []


def ask_groq_chat(messages: list[dict]) -> str:
    """
    Multi-turn conversation via Groq API.
    Uses lower temperature for factual answers.
    Includes auto-discovery fallback if the configured model is unavailable.
    """
    client = _get_client()
    try:
        response = client.chat.completions.create(
            messages=messages,
            model=GROQ_MODEL,
            max_tokens=LLM_MAX_TOKENS,
            temperature=LLM_TEMPERATURE,
            top_p=0.9,
            stream=False,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        err_msg = str(e)
        if "model_not_found" in err_msg or "404" in err_msg:
            avail = _list_active_models()
            print(f"[GROQ] Configured model '{GROQ_MODEL}' not found. Available models for this key: {avail}")
            # Find a suitable text-generation model
            candidates = [
                m for m in avail 
                if not m.startswith("whisper") and "guard" not in m and "orpheus" not in m
            ]
            if candidates:
                fallback_model = candidates[0]
                print(f"[GROQ] Retrying automatically with accessible model: '{fallback_model}'...")
                response = client.chat.completions.create(
                    messages=messages,
                    model=fallback_model,
                    max_tokens=LLM_MAX_TOKENS,
                    temperature=LLM_TEMPERATURE,
                    top_p=0.9,
                    stream=False,
                )
                return response.choices[0].message.content.strip()
        raise
