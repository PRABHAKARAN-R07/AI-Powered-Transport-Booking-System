"""Indian English Text-to-Speech (edge-tts) and Twilio TwiML builder."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Dict, Optional
import uuid
from xml.sax.saxutils import escape

from app.config import get_settings

AUDIO_CACHE: Dict[str, bytes] = {}


async def synthesize_speech_bytes(
    text: str,
    voice: Optional[str] = None,
) -> bytes:
    """Synthesize Indian English speech MP3 bytes using free edge-tts."""
    import edge_tts

    selected_voice = voice or get_settings().tts_voice or "en-IN-NeerjaNeural"
    communicate = edge_tts.Communicate(text=text, voice=selected_voice)
    chunks = []
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)


def synthesize_and_cache_sync(text: str, voice: Optional[str] = None) -> Optional[str]:
    """Generate TTS audio if available, cache in memory, and return audio_id (or None on offline fallback)."""
    try:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # Running inside async FastAPI route: caller should await synthesize_and_cache
            return None

        audio_bytes = asyncio.run(synthesize_speech_bytes(text, voice=voice))
        if not audio_bytes:
            return None
        audio_id = uuid.uuid4().hex
        AUDIO_CACHE[audio_id] = audio_bytes
        if len(AUDIO_CACHE) > 200:
            oldest = next(iter(AUDIO_CACHE))
            AUDIO_CACHE.pop(oldest, None)
        return audio_id
    except Exception:
        return None


async def synthesize_and_cache(text: str, voice: Optional[str] = None) -> Optional[str]:
    """Async helper to synthesize Indian English TTS audio and cache it for playback."""
    try:
        audio_bytes = await synthesize_speech_bytes(text, voice=voice)
        if not audio_bytes:
            return None
        audio_id = uuid.uuid4().hex
        AUDIO_CACHE[audio_id] = audio_bytes
        if len(AUDIO_CACHE) > 200:
            oldest = next(iter(AUDIO_CACHE))
            AUDIO_CACHE.pop(oldest, None)
        return audio_id
    except Exception:
        return None


def build_twiml_response(
    message: str,
    gather_action: str = "/voice/gather",
    expect_input: bool = True,
    audio_url: Optional[str] = None,
    hangup: bool = False,
) -> str:
    """Build Twilio-compatible TwiML XML using Indian English (en-IN)."""
    safe_msg = escape(message)
    speak_tag = (
        f"<Play>{escape(audio_url)}</Play>"
        if audio_url
        else f'<Say voice="Polly.Aditi" language="en-IN">{safe_msg}</Say>'
    )

    if hangup or not expect_input:
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            "<Response>\n"
            f"  {speak_tag}\n"
            "  <Hangup/>\n"
            "</Response>"
        )

    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<Response>\n"
        f'  <Gather input="speech" action="{escape(gather_action)}" method="POST" '
        'language="en-IN" speechTimeout="auto" timeout="6">\n'
        f"    {speak_tag}\n"
        "  </Gather>\n"
        '  <Say voice="Polly.Aditi" language="en-IN">'
        "I did not hear anything. Please tell me your answer, or call us again later."
        "</Say>\n"
        f'  <Redirect method="POST">{escape(gather_action)}</Redirect>\n'
        "</Response>"
    )
