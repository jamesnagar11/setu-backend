import json
import logging
import secrets
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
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

    MEMORY_WINDOW: int = Field(default=16384, ge=256)
    MEMORY_OUTPUT_RESERVE: int = Field(default=1024, ge=1)
    MEMORY_HISTORY_BUDGET: int = Field(default=2400, ge=0)
    MEMORY_SUMMARY_BUDGET: int = Field(default=600, ge=64)
    MEMORY_EVIDENCE_BUDGET: int = Field(default=12288, ge=0)
    MEMORY_RECENT_TURNS: int = Field(default=8, ge=1, le=64)
    MEMORY_SUMMARY_WORKER: bool = False

    LLM_PROVIDER: Literal["ollama", "openrouter", "openai"] = "ollama"
    LLM_MODEL: str = Field(default="qwen3:1.7b", min_length=1)
    OLLAMA_CPU_ONLY: bool = True
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OPENAI_API_KEY: SecretStr = SecretStr("")
    OPENROUTER_API_KEY: SecretStr = SecretStr("")
    OPENROUTER_REASONING_EFFORT: Literal["default", "none", "minimal", "low"] = (
        "default"
    )
    LLM_TEMPERATURE: float = Field(default=0.2, ge=0, le=2)
    LLM_MAX_OUTPUT_TOKENS: int = Field(default=512, ge=1)
    LLM_TIMEOUT_SECONDS: float = Field(default=120, gt=0, le=600)
    LLM_RETRIES: int = Field(default=2, ge=0, le=4)
    LLM_CONCURRENCY: int = Field(default=2, ge=1, le=32)
    LLM_TOOLS: bool = True

    SEARCH_CANDIDATES: int = Field(default=20, ge=1, le=100)
    SEARCH_ANCHORS: int = Field(default=12, ge=1, le=20)
    SEARCH_SUPPORT: int = Field(default=4, ge=0, le=5)
    TYPESAFE_API_KEY: SecretStr = SecretStr("")
    TYPESAFE_MODEL: str = Field(default="jev-latest", min_length=1)
    INTENT_TIMEOUT_SECONDS: float = Field(default=1.5, gt=0, le=10)
    INTENT_MIN_CONFIDENCE: float = Field(default=0.60, ge=0.5, le=1)
    INTENT_ENABLED: bool = True
    MAX_CLARIFICATIONS: int = Field(default=3, ge=1, le=5)
    DOCUMENT_TOOL_ENABLED: bool = True
    DOCUMENT_TIMEOUT_SECONDS: float = Field(default=6, gt=0, le=20)
    SEARCH_RESOLVE_HISTORY: bool = True
    SEARCH_RERANK: bool = True
    SEARCH_PREFETCH_SUPPORT: bool = True
    SEARCH_MIN_RELEVANCE: float = Field(default=0.10, ge=0, le=1)
    WORKFLOW_TIMEOUT_SECONDS: float = Field(default=160, gt=0, le=900)
    WORKFLOW_CONCURRENCY: int = Field(default=4, ge=1, le=32)

    LANGSMITH_API_KEY: SecretStr = SecretStr("")
    LANGSMITH_TRACING: bool | None = None
    LANGSMITH_PROJECT: str = "setu-backend"
    LANGSMITH_ENDPOINT: str = "https://api.smith.langchain.com"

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
    def validate_retrieval(self) -> "Settings":
        if self.SEARCH_ANCHORS > self.SEARCH_CANDIDATES:
            raise ValueError("SEARCH_ANCHORS cannot exceed SEARCH_CANDIDATES")
        return self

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
        elif (
            self.ENVIRONMENT in ("production", "staging")
            and len(self.JWT_SECRET_KEY) < 32
        ):
            raise ValueError(
                "JWT_SECRET_KEY must be at least 32 characters in staging/production environments."
            )
        return self

    @property
    def langsmith_enabled(self) -> bool:
        has_key = bool(self.LANGSMITH_API_KEY.get_secret_value().strip())
        if self.LANGSMITH_TRACING is not None:
            return self.LANGSMITH_TRACING and has_key
        return has_key and self.ENVIRONMENT != "test"


settings = Settings()
