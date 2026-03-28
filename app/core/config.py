"""
Application configuration management using pydantic-settings.
All values can be overridden via environment variables or .env file.
"""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ────────────────────────────────────────────────────────────
    APP_NAME: str = "Policy Intelligence Platform"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: Literal["development", "staging", "production"] = "development"
    DEBUG: bool = False
    API_PREFIX: str = "/api/v1"
    ALLOWED_ORIGINS: list[str] = ["http://localhost:3000", "http://localhost:8000"]

    # ── Security ───────────────────────────────────────────────────────────────
    SECRET_KEY: str = "CHANGE_ME_IN_PRODUCTION_USE_OPENSSL_RAND_HEX_32"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    # ── Database ───────────────────────────────────────────────────────────────
    DATABASE_URL: str = "postgresql+psycopg://postgres:postgres@localhost:5432/policy_platform"
    DATABASE_URL_SYNC: str = "postgresql://postgres:postgres@localhost:5432/policy_platform"
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20
    DB_ECHO: bool = False

    # ── Redis ──────────────────────────────────────────────────────────────────
    REDIS_URL: str = "redis://localhost:6379/0"
    CELERY_BROKER_URL: str = "redis://localhost:6379/1"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/2"

    # ── Qdrant ─────────────────────────────────────────────────────────────────
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_COLLECTION: str = "clause_embeddings"
    USE_QDRANT: bool = True  # False → FAISS fallback

    # ── AI / Embedding ─────────────────────────────────────────────────────────
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_BATCH_SIZE: int = 32
    EMBEDDING_DIMENSION: int = 384

    # ── Conflict Thresholds ────────────────────────────────────────────────────
    BASELINE_T_DUPLICATE: float = 0.90   # similarity >= T1  → Duplicate
    BASELINE_T_MODIFIED: float = 0.70    # T2 <= sim < T1    → Modified
    # Adaptive
    ADAPTIVE_ALPHA: float = 1.5          # T_dup = mean + alpha * std
    ADAPTIVE_PERCENTILE_MODIFIED: float = 75.0

    # ── File Upload ────────────────────────────────────────────────────────────
    UPLOAD_DIR: str = "/tmp/policy_uploads"
    MAX_UPLOAD_SIZE_MB: int = 50
    ALLOWED_EXTENSIONS: list[str] = ["pdf", "txt", "docx"]

    # ── LLM ───────────────────────────────────────────────────────────────────
    OPENAI_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""
    LLM_MODEL: str = "gpt-4o-mini"
    SUMMARY_MODEL: str = "Meta-Llama-3.1-405B-Instruct"
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "mistral"
    LLM_FALLBACK: bool = True   # use extractive summary if no API key
    # SambaNova (OpenAI-compatible)
    SAMBANOVA_API_KEY: str = ""
    SAMBANOVA_BASE_URL: str = "https://api.sambanova.ai/v1"
    SAMBANOVA_MODEL: str = "Meta-Llama-3.1-405B-Instruct"

    # ── Rate Limiting ─────────────────────────────────────────────────────────
    RATE_LIMIT_PER_MINUTE: int = 60
    RATE_LIMIT_BURST: int = 10

    # ── Performance Timeouts ───────────────────────────────────────────
    EMBED_TIMEOUT_SECONDS: float = 60.0     # embedding pipeline deadline
    SEARCH_TIMEOUT_SECONDS: float = 5.0     # similarity search deadline
    ANALYSIS_TIMEOUT_SECONDS: float = 120.0 # full conflict analysis deadline

    # ── Logging ───────────────────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: Literal["json", "console"] = "json"


@lru_cache()
def get_settings() -> Settings:
    """Return cached Settings instance (singleton)."""
    return Settings()
