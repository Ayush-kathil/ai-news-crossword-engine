"""Integration verification for CLI runtime commands and LLM client resilience."""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from pydantic import BaseModel, SecretStr
from typer.testing import CliRunner

from src.agents.base_player import PlayerGuessResponse
from src.cli.commands import app
from src.core.exceptions import LLMClientError
from src.core.llm_client import (
    DeterministicMockLLMClient,
    GeminiLLMClient,
    OpenAICompatibleLLMClient,
)
from src.core.logging import configure_logging
from src.core.schemas import NewsArticle, NewsCategory
from src.intelligence.clue_generator import RefinedClueResponse
from src.intelligence.entity_extractor import (
    ExtractedCandidateBatch,
    _ExtractedCandidateItem,
)
from src.news.cache import NewsCache

_WORDS = [
    ("ARSENAL", NewsCategory.SPORTS),
    ("ROBOTIC", NewsCategory.TECHNOLOGY),
    ("SILICON", NewsCategory.TECHNOLOGY),
    ("NETWORK", NewsCategory.BUSINESS),
    ("ORBITAL", NewsCategory.OTHER),
    ("CAPITAL", NewsCategory.POLITICS),
    ("THEATER", NewsCategory.ENTERTAINMENT),
    ("CLIMATE", NewsCategory.OTHER),
    ("ENERGY", NewsCategory.BUSINESS),
    ("MARKET", NewsCategory.BUSINESS),
    ("FINANCE", NewsCategory.BUSINESS),
    ("SENATE", NewsCategory.POLITICS),
]


def _seed_news_cache(cache_dir: Path, dates: list[date]) -> None:
    cache = NewsCache(cache_dir)
    for d in dates:
        dt = datetime(d.year, d.month, d.day, 10, 0, tzinfo=timezone.utc)
        articles = [
            NewsArticle(
                article_id=f"art_{d.isoformat()}_{idx}",
                title=f"{word.title()} headline on {d.isoformat()}",
                url=f"https://example.com/{d.isoformat()}/{idx}",
                published_at=dt,
                puzzle_date=d,
                category=cat,
                publisher="MockWire",
                text=(
                    f"Verified news report on {d.isoformat()} discussing {word.lower()} "
                    f"developments in detail for crossword grounding."
                ),
                retrieved_at=dt,
            )
            for idx, (word, cat) in enumerate(_WORDS)
        ]
        cache.save(d, articles)


def _mock_llm() -> DeterministicMockLLMClient:
    llm = DeterministicMockLLMClient()

    def _extract(prompt: str, _sys: str) -> ExtractedCandidateBatch:
        for word, _ in _WORDS:
            if word.lower() in prompt.lower():
                return ExtractedCandidateBatch(
                    candidates=[
                        _ExtractedCandidateItem(
                            answer=word,
                            evidence_passage=f"discussing {word.lower()} developments in detail",
                            proposed_clue=f"Topic in daily news ({len(word)} letters)",
                            estimated_difficulty=0.5,
                            confidence=0.9,
                            familiarity_score=0.6,
                        )
                    ]
                )
        return ExtractedCandidateBatch(candidates=[])

    llm.register_handler(ExtractedCandidateBatch, _extract)
    llm.register_handler(
        RefinedClueResponse,
        lambda _p, _s: RefinedClueResponse(clue="Refined news clue for entry", estimated_difficulty=0.5),
    )
    llm.register_handler(
        PlayerGuessResponse,
        lambda p, _s: PlayerGuessResponse(
            guess="ARSENAL" if "Clue ID: 1A" in p or "Clue ID: 1D" in p else "ZZZZZZ"
        ),
    )
    return llm


def test_cli_train_evaluate_report_validate_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "news_cache"
    outputs_dir = tmp_path / "outputs"
    logs_dir = tmp_path / "logs"

    train_dates = [date(2026, 12, 20 + i) for i in range(5)]
    eval_dates = [date(2026, 12, 28 + i) for i in range(3)]
    _seed_news_cache(cache_dir, train_dates + eval_dates)

    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("NEWS_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("OUTPUTS_DIR", str(outputs_dir))
    monkeypatch.setenv("LOGS_DIR", str(logs_dir))

    mock_llm = _mock_llm()
    runner = CliRunner()

    with patch("src.cli.commands.build_llm_client", return_value=mock_llm):
        train_res = runner.invoke(
            app,
            [
                "train",
                "--rounds",
                "5",
                "--dates",
                ",".join(d.isoformat() for d in train_dates),
            ],
        )
        assert train_res.exit_code == 0, train_res.stdout
        assert "Training complete" in train_res.stdout

        eval_res = runner.invoke(
            app,
            [
                "evaluate",
                "--days",
                "3",
                "--dates",
                ",".join(d.isoformat() for d in eval_dates),
            ],
        )
        assert eval_res.exit_code == 0, eval_res.stdout
        assert "Evaluating frozen strategy" in eval_res.stdout

        report_res = runner.invoke(app, ["report"])
        assert report_res.exit_code == 0, report_res.stdout
        assert "Training Experiment Summary" in report_res.stdout

        val_res = runner.invoke(app, ["validate"])
        assert val_res.exit_code == 0, val_res.stdout
        assert "Validated 8 internal puzzle(s)" in val_res.stdout

    assert (outputs_dir / "training" / "improvement_log.json").exists()
    assert (outputs_dir / "training" / "creator_policy.json").exists()
    assert (outputs_dir / "training" / "final_strategy.json").exists()
    assert (outputs_dir / "reports" / "experiment_summary.json").exists()
    for i in range(1, 4):
        assert (outputs_dir / "final" / f"eval_{i}_internal.json").exists()


def test_cli_combined_run_command_success_and_missing_news_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "news_cache"
    outputs_dir = tmp_path / "outputs"
    logs_dir = tmp_path / "logs"

    train_dates = [date(2026, 12, 20 + i) for i in range(5)]
    eval_dates = [date(2026, 12, 28 + i) for i in range(3)]
    _seed_news_cache(cache_dir, train_dates + eval_dates)

    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("NEWS_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("OUTPUTS_DIR", str(outputs_dir))
    monkeypatch.setenv("LOGS_DIR", str(logs_dir))

    mock_llm = _mock_llm()
    runner = CliRunner()

    with patch("src.cli.commands.build_llm_client", return_value=mock_llm):
        res = runner.invoke(
            app,
            [
                "run",
                "--training-rounds",
                "5",
                "--evaluation-days",
                "3",
                "--train-dates",
                ",".join(d.isoformat() for d in train_dates),
                "--eval-dates",
                ",".join(d.isoformat() for d in eval_dates),
            ],
        )
        assert res.exit_code == 0, res.stdout
        assert "Pipeline complete" in res.stdout

        # Failure path: missing news date exits cleanly with code 1
        bad_res = runner.invoke(
            app,
            [
                "run",
                "--training-rounds",
                "1",
                "--evaluation-days",
                "1",
                "--train-dates",
                "2020-01-01",
                "--eval-dates",
                "2020-01-02",
                "--overwrite",
            ],
        )
        assert bad_res.exit_code == 1
        assert "Run failed" in bad_res.stdout

    assert (outputs_dir / "training" / "creator_policy.json").exists()
    assert (outputs_dir / "training" / "improvement_log.json").exists()
    assert (outputs_dir / "reports" / "experiment_summary.json").exists()
    for i in range(1, 4):
        assert (outputs_dir / "final" / f"eval_{i}_internal.json").exists()


class _SampleOut(BaseModel):
    value: int


def test_llm_client_retries_rate_limits_invalid_json_and_redacts_secrets(tmp_path: Path) -> None:
    secret = "sk-live-secret-do-not-leak-99999"
    log_file = tmp_path / "llm_sec.log"
    configure_logging(level="WARNING", log_file=log_file, secrets=[secret])

    # 1. Rate limit (429) followed by valid structured JSON
    calls = {"n": 0}

    def _rate_limit_then_ok(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, request=request, json={"error": "rate_limit"})
        return httpx.Response(
            200,
            request=request,
            json={"choices": [{"message": {"content": '{"value": 42}'}}]},
        )

    transport = httpx.MockTransport(_rate_limit_then_ok)
    orig_client = httpx.Client

    def _patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_client(*args, **kwargs)

    client = OpenAICompatibleLLMClient(api_key=SecretStr(secret), max_retries=2)
    with patch("src.core.llm_client.httpx.Client", side_effect=_patched_client), patch("src.core.llm_client.time.sleep"):
        parsed = client.generate_structured("test", _SampleOut)
    assert parsed.value == 42
    assert calls["n"] == 2

    # 2. Invalid JSON exhausts retries and raises LLMClientError without leaking secret
    bad_transport = httpx.MockTransport(
        lambda req: httpx.Response(200, request=req, json={"choices": [{"message": {"content": "not-json"}}]})
    )

    def _bad_client(*args, **kwargs):
        kwargs["transport"] = bad_transport
        return orig_client(*args, **kwargs)

    with patch("src.core.llm_client.httpx.Client", side_effect=_bad_client), patch("src.core.llm_client.time.sleep"):
        with pytest.raises(LLMClientError) as exc_info:
            client.generate_structured("test", _SampleOut)
    assert secret not in str(exc_info.value)

    # 3. Gemini client HTTP 500 failure raises LLMClientError without leaking secret
    gem_transport = httpx.MockTransport(lambda req: httpx.Response(500, request=req, text="server error"))

    def _gem_client(*args, **kwargs):
        kwargs["transport"] = gem_transport
        return orig_client(*args, **kwargs)

    gem_client = GeminiLLMClient(api_key=SecretStr(secret), max_retries=2)
    with patch("src.core.llm_client.httpx.Client", side_effect=_gem_client), patch("src.core.llm_client.time.sleep"):
        with pytest.raises(LLMClientError) as gem_exc:
            gem_client.generate_structured("test", _SampleOut)
    assert secret not in str(gem_exc.value)

    for h in logging.getLogger("crossword_engine").handlers:
        h.flush()
        h.close()
    assert secret not in log_file.read_text(encoding="utf-8")
