from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, loaded from environment / .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Infrastructure
    database_url: str = "postgresql://docucite:docucite@localhost:5432/docucite"
    redis_url: str = "redis://localhost:6379/0"

    # Embedding (OpenAI-compatible)
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    embedding_cache_ttl_seconds: int = 604_800

    # Chat (OpenAI-compatible)
    chat_base_url: str = "https://api.openai.com/v1"
    chat_api_key: str = ""
    chat_model: str = "gpt-4o-mini"

    # Chunking / retrieval
    chunk_target_tokens: int = 400
    chunk_overlap_tokens: int = 50
    retrieval_top_k: int = 8
    retrieval_candidates: int = 30
    rrf_k: int = 60
    abstain_min_score: float = 0.25
    enable_llm_rerank: bool = False

    # App
    api_port: int = 8000
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
