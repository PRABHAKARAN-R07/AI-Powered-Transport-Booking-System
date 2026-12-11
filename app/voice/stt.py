"""Speech-to-Text helpers supporting Twilio SpeechResult and Groq Whisper."""

from __future__ import annotations

from typing import Optional

from groq import Groq

from app.config import get_settings


def transcribe_audio_bytes(
    audio_bytes: bytes,
    filename: str = "caller.wav",
    language: str = "en",
    client: Optional[Groq] = None,
) -> str:
    """Transcribe caller audio to English text using Groq's free-tier Whisper API."""
    if not audio_bytes:
        raise ValueError("Audio payload is empty.")

    if client is None:
        settings = get_settings()
        if not settings.groq_api_key or settings.groq_api_key == "your_groq_api_key_here":
            raise RuntimeError(
                "GROQ_API_KEY is required for audio file transcription via Groq Whisper."
            )
        client = Groq(api_key=settings.groq_api_key)

    transcription = client.audio.transcriptions.create(
        file=(filename, audio_bytes),
        model="whisper-large-v3-turbo",
        language=language,
        prompt="Indian English goods transport customer mentioning Tamil Nadu cities like Coimbatore, Chennai, Madurai, Tiruppur, Salem, Trichy, Hosur.",
        response_format="text",
    )
    if isinstance(transcription, str):
        return transcription.strip()
    return str(getattr(transcription, "text", transcription)).strip()
