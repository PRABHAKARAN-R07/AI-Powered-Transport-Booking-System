"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
import os

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class Settings:
    """Centralized settings backed by environment variables."""

    def __init__(self) -> None:
        self.base_dir: Path = BASE_DIR
        self.groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()
        self.groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()

        raw_chroma = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
        raw_docs = os.getenv("DOCUMENTS_DIR", "./documents")
        raw_db = os.getenv("DATABASE_PATH", "./data/transport.db")

        self.chroma_persist_dir: Path = self._resolve_path(raw_chroma)
        self.documents_dir: Path = self._resolve_path(raw_docs)
        self.database_path: Path = self._resolve_path(raw_db)
        self.embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()

        self.nominatim_base_url: str = os.getenv(
            "NOMINATIM_BASE_URL", "https://nominatim.openstreetmap.org"
        ).rstrip("/")
        self.osrm_base_url: str = os.getenv(
            "OSRM_BASE_URL", "https://router.project-osrm.org"
        ).rstrip("/")
        self.osm_user_agent: str = os.getenv(
            "OSM_USER_AGENT", "TamilNaduTransportBookingAgent/1.0"
        ).strip()

        self.twilio_account_sid: str = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
        self.twilio_auth_token: str = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
        self.twilio_validate_signature: bool = (
            os.getenv("TWILIO_VALIDATE_SIGNATURE", "false").lower() == "true"
        )
        self.public_base_url: str = os.getenv(
            "PUBLIC_BASE_URL", "http://localhost:7860"
        ).rstrip("/")
        self.tts_provider: str = os.getenv("TTS_PROVIDER", "edge_tts").strip()
        self.tts_voice: str = os.getenv("TTS_VOICE", "en-IN-NeerjaNeural").strip()

        self.admin_username: str = os.getenv("ADMIN_USERNAME", "admin").strip()
        self.admin_password: str = os.getenv("ADMIN_PASSWORD", "changeme").strip()
        self.port: int = int(os.getenv("PORT", "7860"))

    @staticmethod
    def _resolve_path(raw_path: str) -> Path:
        path = Path(raw_path)
        if not path.is_absolute():
            return (BASE_DIR / path).resolve()
        return path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
