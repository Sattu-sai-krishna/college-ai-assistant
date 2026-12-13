"""Hosted inference for bounded uploads with explicit consent."""
from pathlib import Path
import base64
import requests
from utils.config import GEMINI_API_KEY, GEMINI_MODEL
from rag_engine.groq_api import _get_client


def process_input(file_path, kind):
    path = Path(file_path)
    if kind == "audio":
        with path.open("rb") as audio:
            return _get_client().with_options(timeout=60, max_retries=0).audio.transcriptions.create(
                file=(path.name, audio), model="whisper-large-v3-turbo"
            ).text
    mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".png": "image/png", ".mp4": "video/mp4"}[path.suffix]
    if not GEMINI_API_KEY:
        raise RuntimeError("Missing Gemini configuration")
    response = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
        headers={"x-goog-api-key": GEMINI_API_KEY}, timeout=(5, 60),
        json={"contents": [{"parts": [
            {"text": "Transcribe visible questions and describe this media concisely."},
            {"inline_data": {"mime_type": mime,
                             "data": base64.b64encode(path.read_bytes()).decode("ascii")}}
        ]}]})
    response.raise_for_status()
    return response.json()["candidates"][0]["content"]["parts"][0]["text"]

