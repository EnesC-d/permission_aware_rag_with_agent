from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PERMRAG_",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    # ---- identity -------------------------------------------------------
    app_name: str = "permrag"
    environment: str = "local"
    log_level: str = "INFO"

    # ---- corpus / indexing ---------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data" / "corpus"
    cache_dir: Path = PROJECT_ROOT / ".cache"
    tiktoken_cache_dir: Path = PROJECT_ROOT / ".cache" / "tiktoken"

    chunk_size: int = 500
    chunk_overlap: int = 75
    tiktoken_encoding: str = "cl100k_base"

    embedding_provider: Literal["onnx", "hashing"] = "onnx"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_model_dir: Path = PROJECT_ROOT / ".cache" / "models" / "bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_batch_size: int = 32

    # ---- retrieval ------------------------------------------------------
    top_k: int = 5
    retrieval_mode: Literal["hybrid", "vector"] = "hybrid"
    candidate_k: int = 20
    # Coarse cosine floor that drops obviously unrelated text. Absolute BGE
    # scores overlap too much for this to be a strict relevance gate; the model
    # is also instructed to refuse when the context is insufficient.
    min_score: float = 0.40

    # ---- agent ----------------------------------------------------------
    agent_enabled: bool = True
    agent_max_tool_calls: int = 4

    # ---- generation (DeepSeek is OpenAI-compatible) ---------------------
    # "langchain" uses ChatOpenAI + ChatPromptTemplate (LCEL); "deepseek" is
    # the small direct httpx client kept as a dependency-free fallback.
    llm_provider: Literal["langchain", "deepseek", "stub"] = "langchain"
    deepseek_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("PERMRAG_DEEPSEEK_API_KEY", "DEEPSEEK_API_KEY"),
    )
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 900
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2

    # USD per 1M tokens; used for an *estimate* only.
    price_input_per_mtok: float = 0.28
    price_cached_input_per_mtok: float = 0.028
    price_output_per_mtok: float = 0.42

    # ---- authentication ------------------------------------------------
    jwt_secret: SecretStr = SecretStr("dev-only-change-me-please-32-bytes!")
    jwt_issuer: str = "permrag-dev"
    jwt_audience: str = "permrag"
    jwt_ttl_seconds: int = 3600
    # MOCK API keys for the demo: {"key": ["hr"]}. Real deployments use a
    # secrets manager and a key->principal table.
    api_keys: dict[str, list[str]] = Field(default_factory=dict)

    # ---- database -------------------------------------------------------
    db_mode: Literal["embedded", "external"] = "embedded"
    database_url: str = "postgresql://postgres@127.0.0.1:55432/permrag"
    embedded_pg_port: int = 55432
    embedded_pgdata: Path = PROJECT_ROOT / ".pgdata"
    embedded_pg_start_timeout: float = 30.0

    # ---- behaviour ------------------------------------------------------
    fallback_answer: str = (
        "I couldn't find that in the documents you have access to."
    )
    trace_enabled: bool = True
    trace_dir: Path = PROJECT_ROOT / "var" / "traces"
    http_referer: str = "https://github.com/local/permrag"

    @property
    def resolved_jwt_secret(self) -> str:
        return self.jwt_secret.get_secret_value()

    @property
    def using_default_jwt_secret(self) -> bool:
        return self.resolved_jwt_secret == "dev-only-change-me-please-32-bytes!"

    @property
    def resolved_deepseek_key(self) -> str | None:
        """Accept PERMRAG_DEEPSEEK_API_KEY *or* the standard DEEPSEEK_API_KEY."""
        if self.deepseek_api_key is not None:
            value = self.deepseek_api_key.get_secret_value().strip()
            if value:
                return value
        env_value = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        return env_value or None

    def ensure_dirs(self) -> None:
        for path in (
            self.cache_dir,
            self.tiktoken_cache_dir,
            self.embedding_model_dir,
            self.trace_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
