"""Application configuration and lazy Sarvam AI client factory."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    from sarvamai import SarvamAI

BACKEND_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BACKEND_DIR / ".env"
PLACEHOLDER_SARVAM_KEY = "your_sarvam_api_subscription_key_here"


class Settings(BaseSettings):
    """Typed environment settings loaded from ``backend/.env``."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    SARVAM_API_KEY: str = ""
    ALLOWED_ORIGINS: str = "http://localhost:3000,http://127.0.0.1:3000"
    CONFIDENCE_THRESHOLD: float = 0.58
    MAX_PDF_MB: int = 10
    MAX_AUDIO_MB: int = 5
    ENVIRONMENT: Literal["development", "production"] = "development"
    LOG_LEVEL: str = "INFO"
    CHROMA_PERSIST_DIR: str = str(BACKEND_DIR / "chroma_store")
    CHUNK_STORE_DIR: str = str(BACKEND_DIR / "app" / "presets" / "chunks")
    EMBEDDING_MODEL: str = "embeddinggemma-2"
    SARVAM_EMBEDDINGS_URL: str = "https://api.sarvam.ai/v2/embeddings"
    LLM_MODEL: str = "sarvam-105b"
    LLM_MAX_TOKENS: int = 3800
    TTS_MODEL: str = "bulbul:v4-flash"
    TTS_SPEAKER: str = "ishita_hi_edtech"
    TTS_SAMPLE_RATE: Literal[16000, 24000] = 16000
    ASR_MODEL: str = "saaras:v4"
    TUTOR_MODEL: str = "sarvam-105b-conversations"
    AUDIO_STORE_DIR: str = str(BACKEND_DIR / "app" / "presets" / "audio")
    BUNDLE_STORE_DIR: str = str(BACKEND_DIR / "app" / "presets" / "bundles")
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_INGEST: str = "6/minute"
    RATE_LIMIT_TRANSCRIBE: str = "20/minute"
    RATE_LIMIT_TUTOR: str = "30/minute"
    RATE_LIMIT_DEFAULT: str = "60/minute"

    @property
    def allowed_origins_list(self) -> list[str]:
        """Return parsed, non-empty CORS origin strings."""
        return [
            origin.strip()
            for origin in self.ALLOWED_ORIGINS.split(",")
            if origin.strip()
        ]

    @property
    def max_pdf_bytes(self) -> int:
        """Maximum allowed PDF upload size in bytes."""
        return self.MAX_PDF_MB * 1024 * 1024

    @property
    def max_audio_bytes(self) -> int:
        """Maximum allowed audio upload size in bytes."""
        return self.MAX_AUDIO_MB * 1024 * 1024

    @property
    def sarvam_key_configured(self) -> bool:
        """Return True only when a non-placeholder Sarvam API key is present."""
        key = self.SARVAM_API_KEY.strip()
        return bool(key) and key != PLACEHOLDER_SARVAM_KEY


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings singleton."""
    return Settings()


@lru_cache
def get_sarvam_client() -> SarvamAI:
    """Return lazy cached SarvamAI client after validating API key configuration."""
    settings = get_settings()
    if not settings.sarvam_key_configured:
        raise RuntimeError("SARVAM_API_KEY is not configured in backend/.env")

    from sarvamai import SarvamAI

    return SarvamAI(api_subscription_key=settings.SARVAM_API_KEY.strip())
