import json
import logging
import secrets
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

_DEV_FALLBACK_SECRET = secrets.token_urlsafe(48)


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    APP_NAME: str = "Setu Backend"
    ENVIRONMENT: Literal["development", "staging", "production", "test"] = "development"
    DEBUG: bool = False
    API_V1_PREFIX: str = "/api/v1"

    DATABASE_URL: str
    DB_ECHO: bool = False
    AUTO_CREATE_TABLES: bool = True

    JWT_SECRET_KEY: str = ""
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=30, ge=1, le=1440)
    REFRESH_TOKEN_EXPIRE_DAYS: int = Field(default=7, ge=1, le=90)

    PRELOAD_RETRIEVER: bool = False

    VOICE_ENGINE: Literal["vosk", "hinglish-swift"] = "vosk"
    VOICE_VAD_PATH: str = "models/silero_vad.onnx"
    VOICE_MODEL_PATH: str = ""
    VOICE_WORKERS: int = Field(default=4, ge=1, le=32)
    VOICE_MAX_SESSIONS: int = Field(default=32, ge=1)
    VOICE_LOG_TRANSCRIPTS: bool = False

    CORS_ORIGINS: list[str] = ["http://localhost:3000", "http://localhost:5173"]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("API_V1_PREFIX")
    @classmethod
    def normalize_api_prefix(cls, value: str) -> str:
        prefix = value.strip()
        if not prefix.startswith("/"):
            prefix = f"/{prefix}"
        return prefix.rstrip("/")

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("["):
                return json.loads(stripped)
            return [item.strip() for item in stripped.split(",") if item.strip()]
        return value

    @model_validator(mode="after")
    def validate_security_settings(self) -> "Settings":
        if not self.JWT_SECRET_KEY:
            if self.ENVIRONMENT in ("production", "staging"):
                raise ValueError(
                    "JWT_SECRET_KEY must be explicitly set in staging/production environments."
                )
            logger.warning(
                "JWT_SECRET_KEY is not set; using an ephemeral secret for %s.",
                self.ENVIRONMENT,
            )
            self.JWT_SECRET_KEY = _DEV_FALLBACK_SECRET
        elif self.ENVIRONMENT in ("production", "staging") and len(self.JWT_SECRET_KEY) < 32:
            raise ValueError(
                "JWT_SECRET_KEY must be at least 32 characters in staging/production environments."
            )
        return self


settings = Settings()
