"""
utils/config.py — Centralized configuration loaded from .env
All API keys and tunable parameters live here.
"""
import os
from dotenv import load_dotenv

# ── Load .env file (project root) ──
_env_path = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"
)
load_dotenv(_env_path)

# ── API KEYS (from environment — never hardcoded) ──
GROQ_API_KEY: str = os.environ.get("GROQ_API_KEY", "")
GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "")

# ── PATHS ──
VECTOR_PATH = "embeddings/college_index.faiss"
CHUNKS_PATH = "embeddings/chunks.npy"

# ── MODEL SETTINGS ──
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
LLM_TEMPERATURE = 0.5                     # lower = more factual
LLM_MAX_TOKENS = 1500

# ── RAG SETTINGS ──
SIMILARITY_THRESHOLD = 0.7
RETRIEVAL_TOP_K = 8
MAX_CONTEXT_CHARS = 4000
DUPLICATE_SIMILARITY = 0.95                # strict dedup — was 0.85

# ── CONVERSATION SETTINGS ──
MAX_HISTORY = 12

# ── SELF-LEARNING SETTINGS ──
LEARNING_QUALITY_THRESHOLD = 30            # min answer length to learn from
LEARNING_MIN_QUESTION_LEN = 5
MAX_KNOWLEDGE_BASE_SIZE = int(os.environ.get("MAX_KNOWLEDGE_BASE_SIZE", "5000"))

# ── RATE LIMITING ──
RATE_LIMIT_PER_MINUTE = int(os.environ.get("RATE_LIMIT_PER_MINUTE", "30"))

# ── QUERY CACHE TTL (seconds) ──
QUERY_CACHE_TTL = 3600                     # 1 hour

# ── OFFLINE MODE (commented out so model can download on first run) ──
# os.environ["HF_HUB_OFFLINE"] = "1"
# os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"