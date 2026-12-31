"""Unit and security tests for core config, secret redaction, and DTO isolation."""

from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from src.core.config import load_config
from src.core.exceptions import ConfigurationError
from src.core.llm_client import build_llm_client
from src.core.logging import configure_logging
from src.core.schemas import (
    CreatorClueEntry,
    CreatorPuzzleRecord,
    CreatorStrategy,
    Direction,
    NewsCategory,
)


def test_load_config_defaults_and_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-value-123456")
    sources_yaml = tmp_path / "sources.yaml"
    sources_yaml.write_text(
        "sources:\n  - name: Test Sport\n    url: https://example.com/rss\n    category: sports\n",
        encoding="utf-8",
    )
    cfg = load_config(env_file=None, sources_file=sources_yaml)
    assert cfg.llm_provider == "mock"
    assert len(cfg.sources) == 1
    assert cfg.sources[0].category == NewsCategory.SPORTS
    # SecretStr must not expose raw secret in repr
    assert "sk-test-secret-value-123456" not in repr(cfg)


def test_build_llm_client_requires_key_for_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = load_config(env_file=None, sources_file=None)
    with pytest.raises(ConfigurationError):
        build_llm_client(cfg)


def test_secret_redaction_in_logs(tmp_path: Path) -> None:
    log_file = tmp_path / "test.log"
    secret = "sk-supersecretkey987654321"
    logger = configure_logging(level="INFO", log_file=log_file, secrets=[secret])
    logger.info("Using key %s and Authorization: Bearer tok_abc123xyz", secret)
    for handler in logger.handlers:
        handler.flush()
        handler.close()

    contents = log_file.read_text(encoding="utf-8")
    assert secret not in contents
    assert "tok_abc123xyz" not in contents
    assert "[REDACTED]" in contents


def test_creator_to_player_dto_strips_sensitive_fields() -> None:
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    entry = CreatorClueEntry(
        clue_id="1A",
        number=1,
        direction=Direction.ACROSS,
        row=0,
        col=0,
        answer="ARSENAL",
        clue="North London Premier League club",
        topic=NewsCategory.SPORTS,
        article_id="art_123",
        source_url="https://example.com/sport/1",
        published_at=now,
        evidence_passage="Arsenal won the match in North London.",
        estimated_difficulty=0.4,
        familiarity_score=0.9,
    )
    record = CreatorPuzzleRecord(
        puzzle_id="puz_1",
        puzzle_date=date(2026, 12, 30),
        grid=[["A"] * 9 for _ in range(9)],
        entries=[entry],
        strategy_snapshot=CreatorStrategy(),
        created_at=now,
    )
    player_view = record.to_player_view()
    serialized = player_view.model_dump_json()

    assert "ARSENAL" not in serialized
    assert "evidence_passage" not in serialized
    assert "source_url" not in serialized
    assert "strategy_snapshot" not in serialized
    assert player_view.clues[0].length == 7
    assert player_view.clues[0].clue == "North London Premier League club"
