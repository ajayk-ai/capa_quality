"""Typed settings, loaded once from the environment / .env.

Every tunable that used to be read ad hoc with `os.environ.get(...)` in three
different modules now has a single source of truth here, validated at import
time instead of failing deep inside a batch loop.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")

    # Stage 2 — classification
    gemini_model: str = Field(default="gemini-flash-latest", alias="GEMINI_MODEL")
    gemini_fallback_models: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["gemini-2.5-flash", "gemini-pro-latest"],
        alias="GEMINI_FALLBACK_MODELS",
    )

    # Stage 3 — glossary verification
    enable_verification: bool = Field(default=True, alias="ENABLE_VERIFICATION")
    gemini_verify_model: str = Field(default="gemini-pro-latest", alias="GEMINI_VERIFY_MODEL")
    gemini_verify_fallback_models: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["gemini-flash-latest"],
        alias="GEMINI_VERIFY_FALLBACK_MODELS",
    )

    # Stage 1b — embedding hints
    enable_embeddings: bool = Field(default=True, alias="ENABLE_EMBEDDINGS")
    gemini_embedding_model: str = Field(default="gemini-embedding-001", alias="GEMINI_EMBEDDING_MODEL")
    embedding_similarity_threshold: float = Field(default=0.90, alias="EMBEDDING_SIMILARITY_THRESHOLD")

    # Stage 2 — seed the glossary with capa_quality/taxonomy.py's starting
    # categories before batch 1, instead of the model inventing names for
    # common defect types from an empty glossary.
    seed_taxonomy: bool = Field(default=True, alias="SEED_TAXONOMY")

    # App server
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")
    app_port: int = Field(default=8501, alias="APP_PORT")

    @field_validator("gemini_fallback_models", "gemini_verify_fallback_models", mode="before")
    @classmethod
    def _split_csv(cls, v: object) -> object:
        if isinstance(v, str):
            return [m.strip() for m in v.split(",") if m.strip()]
        return v

    @property
    def api_key_configured(self) -> bool:
        return bool(self.gemini_api_key.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def require_api_key() -> str:
    """Returns the configured Gemini key, raising the standard setup error if
    it's missing. Single source of truth for the key check used by every
    LLM-touching module."""
    settings = get_settings()
    if not settings.api_key_configured:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key "
            "(https://aistudio.google.com/apikey)."
        )
    return settings.gemini_api_key


def inject_truststore() -> None:
    """Workaround for the corporate-proxy setup this runs behind: installs the
    system trust store into Python's default SSL context so outbound HTTPS to
    Gemini (via LangChain/google-genai) doesn't fail certificate validation.
    Idempotent, safe to call before any Gemini client is constructed."""
    import truststore

    truststore.inject_into_ssl()
