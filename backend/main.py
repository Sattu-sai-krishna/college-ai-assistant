"""
backend/main.py — FastAPI server with rate limiting, health check,
request validation, and clean endpoint design.
"""
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from fastapi import FastAPI, UploadFile, Request, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from backend.profile_chat import profile_stream
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from collections import defaultdict
""" 
PULLING MODULES  FORM THE CREATED VARIABLE IN PROJECT
"""
from rag_engine.pipeline import ask, clear_history, get_history_length
from rag_engine.notes_generator import generate_notes
from tempfile import NamedTemporaryFile
from starlette.concurrency import run_in_threadpool
import psutil
import logging
from threading import BoundedSemaphore
from fastapi.responses import JSONResponse
from database.db import store_feedback, get_stats as get_db_stats
from self_learning.learner import get_stats as get_kb_stats, learn_from_feedback, force_flush
from utils.config import RATE_LIMIT_PER_MINUTE

app = FastAPI(title="College AI Assistant", version="2.0.0")

_slots = BoundedSemaphore(2)


@app.middleware("http")
async def resource_limits(request, call_next):
    if request.method != "POST":
        return await call_next(request)
    if not _slots.acquire(blocking=False):
        return JSONResponse({"detail": "Busy, retry shortly"}, status_code=503)
    try:
        return await call_next(request)
    finally:
        _slots.release()
        logging.getLogger("uvicorn.error").info(
            "POST completed rss_mib=%.1f", psutil.Process().memory_info().rss / 1048576)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
TEMP_DIR = PROJECT_ROOT / "temp"
TEMP_DIR.mkdir(exist_ok=True)
FRONTEND_DIR = PROJECT_ROOT / "frontend"


# Rate Limiting — in-memory sliding window per IP
_rate_store: dict[str, list[float]] = defaultdict(list)


def _check_rate_limit(client_ip: str) -> bool:
    """Return True if the request is allowed, False if rate-limited."""
    now = time.time()
    window = 60.0  # 1 minute window
    timestamps = _rate_store[client_ip]

    # Remove timestamps older than the window
    _rate_store[client_ip] = [t for t in timestamps if now - t < window]

    if len(_rate_store[client_ip]) >= RATE_LIMIT_PER_MINUTE:
        return False

    _rate_store[client_ip].append(now)
    return True



# Request Models (with validation)
class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)


class ProfileRequest(AskRequest):
    previous_question: str = Field(default="", max_length=1000)


@app.post("/portfolio/ask")
async def portfolio_ask(payload: ProfileRequest, request: Request):
    if not _check_rate_limit(request.client.host):
        raise HTTPException(429, "Try again shortly")
    return StreamingResponse(
        profile_stream(payload.question, payload.previous_question),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
    )


class FeedbackRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)
    answer: str = Field(..., min_length=1, max_length=3000)
    rating: str = Field(..., pattern=r"^(up|down)$")


class NotesRequest(BaseModel):
    topic: str = Field(..., min_length=2, max_length=500)
    detail_level: str = Field(default="detailed", pattern=r"^(brief|detailed|comprehensive)$")


# Health Check
@app.get("/")
def serve_home():
    """Serve the frontend app from the backend server."""
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/index.html")
def serve_index():
    """Serve the main frontend page."""
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/auth.html")
def serve_auth():
    """Serve the login/signup frontend page."""
    return FileResponse(FRONTEND_DIR / "auth.html")


@app.get("/health")
def health_check():
    """Health check endpoint for monitoring."""
    return {
        "status": "healthy",
        "rss_mib": round(psutil.Process().memory_info().rss / 1048576, 1),
        "version": "2.0.0",
        "timestamp": time.time(),
    }


# Ask Endpoint (rate-limited)
@app.post("/ask")
def ask_text(data: AskRequest, request: Request):
    client_ip = request.client.host if request.client else "unknown"

    if not _check_rate_limit(client_ip):
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Max {RATE_LIMIT_PER_MINUTE} requests/minute.",
        )

    question = data.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is required")

    answer = ask(question)
    return {"answer": answer}


# Agentic Query Endpoint (LangGraph State Machine)
@app.post("/agent/ask")
def ask_agent(data: AskRequest, request: Request):
    """
    Stateful Agentic RAG endpoint powered by LangGraph.
    Includes dynamic confidence evaluation, autonomous web fallback, and citation synthesis.
    """
    client_ip = request.client.host if request.client else "unknown"

    if not _check_rate_limit(client_ip):
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Max {RATE_LIMIT_PER_MINUTE} requests/minute.",
        )

    question = data.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is required")

    try:
        from rag_engine.agent_graph import agent_app
        initial_state = {
            "question": question,
            "documents": [],
            "confidence": 0.0,
            "searched_web": False,
            "search_data": {},
            "generation": "",
            "retry_count": 0,
            "steps": [],
        }
        final_state = agent_app.invoke(initial_state)
        return {
            "answer": final_state["generation"],
            "confidence": round(final_state.get("confidence", 0.0), 3),
            "searched_web": final_state.get("searched_web", False),
            "sources_count": len(final_state.get("documents", [])),
            "agent_steps": final_state.get("steps", []),
        }
    except Exception as e:
        print(f"[AGENT ERR] Falling back to standard ask pipeline: {e}")
        return {"answer": ask(question), "fallback": True}



# Notes Generation Endpoint (rate-limited)
@app.post("/generate-notes")
def generate_notes_endpoint(data: NotesRequest, request: Request):
    """Generate AI-powered study notes on any topic."""
    client_ip = request.client.host if request.client else "unknown"

    if not _check_rate_limit(client_ip):
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Max {RATE_LIMIT_PER_MINUTE} requests/minute.",
        )

    topic = data.topic.strip()
    if not topic:
        raise HTTPException(status_code=400, detail="Topic is required")

    notes = generate_notes(topic, data.detail_level)
    return {"topic": topic, "detail_level": data.detail_level, "notes": notes}


# Feedback Endpoint

@app.post("/feedback")
def submit_feedback(data: FeedbackRequest):
    """Store user feedback (thumbs up/down) and adjust learning."""
    store_feedback(data.question, data.answer, data.rating)
    learn_from_feedback(data.question, data.answer, data.rating)
    return {"status": "ok", "message": f"Feedback '{data.rating}' recorded"}


# Stats Endpoint

@app.get("/stats")
def get_stats():
    """Return knowledge base and database statistics."""
    return {
        "database": get_db_stats(),
        "knowledge_base": get_kb_stats(),
        "conversation_length": get_history_length(),
    }


# Clear History Endpoint

@app.post("/clear")
def clear():
    """Clear conversation history and flush pending learns."""
    force_flush()
    clear_history()
    return {"status": "ok", "message": "Conversation history cleared"}


# ─────────────────────────────────────────────────────────────────
# File Upload Endpoint
# ─────────────────────────────────────────────────────────────────
@app.post("/upload")
async def upload_file(file: UploadFile, consent: bool = False):
    file_path = None
    try:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Missing filename")

        safe_name = Path(file.filename).name
        ext = safe_name.lower()
        if not ext.endswith((".wav", ".mp3", ".m4a", ".jpg", ".jpeg", ".png", ".mp4")):
            raise HTTPException(status_code=400, detail="Unsupported file type")

        if os.getenv("MINILM_DIR"):
            if not consent:
                raise HTTPException(400, "Consent required for external media processing")
            from multimodal.remote import process_input
        else:
            from multimodal.router import process_input

        suffix = Path(ext).suffix
        with NamedTemporaryFile(dir=TEMP_DIR, suffix=suffix, delete=False) as output:
            file_path = output.name
            while chunk := await file.read(65536):
                if output.tell() + len(chunk) > 8 * 1024 * 1024:
                    raise HTTPException(413, "Maximum upload size is 8 MiB")
                output.write(chunk)
        kind = "video" if suffix == ".mp4" else (
            "audio" if suffix in (".wav", ".mp3", ".m4a") else "image")
        text = await run_in_threadpool(process_input, file_path, kind)
        if not text.strip():
            raise HTTPException(422, "No text detected")
        answer = await run_in_threadpool(ask, text[:1000])

        return {"interpreted_text": text, "answer": answer}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail="Media processing failed") from e
    finally:
        if file_path:
            try:
                os.remove(file_path)
            except OSError:
                pass


app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR), name="frontend")
