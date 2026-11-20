"""
multimodal/audio_processor.py — Speech-to-text using faster-whisper.
Uses 'small' model for better accuracy with Indian English accents.
"""

_model = None


def _load_model():
    """Lazy-load Whisper model only when first needed."""
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        # Use 'small' for better accuracy (especially Indian English)
        # Falls back to 'base' if 'small' is not available
        try:
            _model = WhisperModel("small", compute_type="int8")
        except Exception:
            _model = WhisperModel("base")


def audio_to_text(audio_path):
    """
    Transcribe audio file to text.
    Supports WAV, MP3, and other audio formats.
    Optimized for Indian English accents.
    """
    _load_model()
    segments, info = _model.transcribe(
        audio_path,
        language="en",           # Force English for better accuracy
        beam_size=5,             # Better search for accurate transcription
        best_of=3,               # Consider top 3 candidates
        vad_filter=True,         # Filter out silence/noise
    )
    text = " ".join([s.text.strip() for s in segments if s.text.strip()])
    return text if text else "Could not transcribe audio. Please try again with clearer audio."