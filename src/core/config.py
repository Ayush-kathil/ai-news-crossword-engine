"""Application configuration loaded from environment variables and YAML."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, field_validator

from src.core.exceptions import ConfigurationError
from src.core.schemas import NewsCategory


class NewsSourceConfig(BaseModel):
    """Single configurable news feed/source entry."""

    name: str = Field(min_length=1)
    url: str = Field(min_length=1)
    category: NewsCategory
    enabled: bool = True


class AppConfig(BaseModel):
    """Top-level immutable configuration for the AI News Crossword Engine."""

    llm_provider: Literal["mock", "openai", "gemini"] = "mock"
    llm_model: str = "gpt-4o-mini"
    openai_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    news_api_key: SecretStr | None = None

    random_seed: int = 42
    request_timeout_seconds: float = Field(default=20.0, gt=0.0, le=120.0)
    max_retries: int = Field(default=3, ge=1, le=10)
    log_level: str = "INFO"

    news_cache_dir: Path = Path("data/news_cache")
    outputs_dir: Path = Path("outputs")
    logs_dir: Path = Path("logs")
    sources: list[NewsSourceConfig] = Field(default_factory=list)

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = value.upper()
        if upper not in allowed:
            raise ValueError(f"Unsupported log_level '{value}'. Expected one of {sorted(allowed)}.")
        return upper

    def secret_values(self) -> list[str]:
        """Return non-empty secret strings for log redaction."""
        values: list[str] = []
        for secret in (self.openai_api_key, self.gemini_api_key, self.news_api_key):
            if secret is not None:
                raw = secret.get_secret_value().strip()
                if raw:
                    values.append(raw)
        return values


def load_sources_yaml(path: Path) -> list[NewsSourceConfig]:
    """Load news sources from a YAML file."""
    if not path.exists():
        return []
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Failed to parse sources YAML at {path}: {exc}") from exc

    items = raw.get("sources", [])
    if not isinstance(items, list):
        raise ConfigurationError(f"Expected 'sources' list in {path}.")
    return [NewsSourceConfig.model_validate(item) for item in items]


def load_config(
    env_file: Path | None = Path(".env"),
    sources_file: Path | None = Path("config/sources.yaml"),
) -> AppConfig:
    """Load application configuration from .env, environment variables, and YAML."""
    if env_file is not None and env_file.exists():
        load_dotenv(dotenv_path=env_file, override=False)

    def _opt_secret(name: str) -> SecretStr | None:
        val = os.getenv(name, "").strip()
        return SecretStr(val) if val else None

    sources = load_sources_yaml(sources_file) if sources_file is not None else []

    try:
        return AppConfig(
            llm_provider=os.getenv("LLM_PROVIDER", "mock").strip().lower(),  # type: ignore[arg-type]
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip(),
            openai_api_key=_opt_secret("OPENAI_API_KEY"),
            gemini_api_key=_opt_secret("GEMINI_API_KEY"),
            news_api_key=_opt_secret("NEWS_API_KEY"),
            random_seed=int(os.getenv("RANDOM_SEED", "42")),
            request_timeout_seconds=float(os.getenv("REQUEST_TIMEOUT_SECONDS", "20.0")),
            max_retries=int(os.getenv("MAX_RETRIES", "3")),
            log_level=os.getenv("LOG_LEVEL", "INFO").strip(),
            news_cache_dir=Path(os.getenv("NEWS_CACHE_DIR", "data/news_cache")),
            outputs_dir=Path(os.getenv("OUTPUTS_DIR", "outputs")),
            logs_dir=Path(os.getenv("LOGS_DIR", "logs")),
            sources=sources,
        )
    except Exception as exc:
        raise ConfigurationError(f"Invalid configuration: {exc}") from exc
