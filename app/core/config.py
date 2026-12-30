"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the RAG assistant."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "Enterprise Customer Support RAG"
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"
    API_PREFIX: str = "/api/v1"

    # Database
    DATABASE_URL: str = "postgresql+psycopg://postgres:postgres@localhost:5432/rag_db"

    # Redis / Celery
    REDIS_URL: str = "redis://localhost:6379/0"
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/1"

    # JWT
    JWT_SECRET_KEY: str = "change-me-in-production"
    JWT_ALGORITHM: str = "HS256"
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    # POST /api/v1/chat/token issues a token for any tenant and role. It exists for local
    # development and the demo UI; turn it off wherever a real identity provider issues tokens.
    AUTH_DEV_TOKEN_ENABLED: bool = True

    # Ollama's native API, used by ChatOllama and OllamaEmbeddings (no /v1 suffix).
    # These names match .env.example. Compose pulls both models on startup and
    # points the API and worker at the ollama service.
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    LLM_MODEL: str = "qwen3:4b"
    LLM_TEMPERATURE: float = 0.2
    # Seconds to wait for Ollama before failing a chat or embedding call.
    LLM_TIMEOUT_SECONDS: float = 90.0
    EMBEDDING_MODEL: str = "nomic-embed-text"
    EMBEDDING_DIMENSIONS: int = 768

    # RAG tuning. Chunk size and overlap are cl100k token counts.
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 100
    RETRIEVAL_TOP_K: int = 5
    RETRIEVAL_SIMILARITY_THRESHOLD: float = 0.7

    # Uploads
    UPLOAD_DIR: str = "/tmp/rag_uploads"
    MAX_UPLOAD_SIZE_MB: int = 10
    ALLOWED_UPLOAD_EXTENSIONS: str = ".txt,.md,.pdf"

    # LangSmith tracing. Off unless LANGSMITH_TRACING is true and an API key is set.
    # Traces include questions and retrieved excerpts: keep the project private.
    LANGSMITH_TRACING: bool = False
    LANGSMITH_API_KEY: SecretStr = SecretStr("")
    LANGSMITH_PROJECT: str = "customer-support-rag"
    LANGSMITH_ENDPOINT: str = "https://api.smith.langchain.com"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


settings = get_settings()
