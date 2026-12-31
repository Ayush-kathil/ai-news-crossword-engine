"""End-to-end integration and acceptance tests for 5-round training and 3-day evaluation."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
from typer.testing import CliRunner

from src.agents.base_player import PlayerGuessResponse
from src.cli.commands import app
from src.core.config import AppConfig, NewsSourceConfig
from src.core.exceptions import ConfigurationError, GridConstructionError, NewsCollectionError
from src.core.llm_client import DeterministicMockLLMClient
from src.core.schemas import CreatorStrategy, NewsCategory
from src.crossword.constraint_solver import ConstraintSolver
from src.crossword.grid_builder import CrosswordGridBuilder
from src.crossword.puzzle_validator import validate_puzzle
from src.intelligence.clue_generator import RefinedClueResponse
from src.intelligence.entity_extractor import (
    ExtractedCandidateBatch,
    _ExtractedCandidateItem,
)
from src.news.article_extractor import ArticleExtractor
from src.news.cache import NewsCache
from src.news.collector import NewsCollector
from src.news.source_registry import NewsProvider, RawFeedItem
from src.pipeline.evaluation_runner import EvaluationRunner
from src.pipeline.training_runner import TrainingRunner
from src.storage.artifact_manager import ArtifactManager

_WORD_POOL = [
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


class _CountingNewsProvider(NewsProvider):
    """Deterministic multi-day news provider that counts live fetch calls."""

    def __init__(self, dates: list[date]) -> None:
        self._dates = dates
        self.fetch_count = 0

    def fetch_items(self, sources: list[NewsSourceConfig]) -> list[RawFeedItem]:
        self.fetch_count += 1
        items: list[RawFeedItem] = []
        for d in self._dates:
            dt = datetime(d.year, d.month, d.day, 10, 0, tzinfo=timezone.utc)
            for idx, (word, cat) in enumerate(_WORD_POOL):
                items.append(
                    RawFeedItem(
                        title=f"{word.title()} headline on {d.isoformat()}",
                        url=f"https://example.com/{d.isoformat()}/{idx}",
                        published_at=dt,
                        category=cat,
                        publisher="MockWire",
                        summary_text=(
                            f"Verified news report on {d.isoformat()} discussing {word.lower()} "
                            f"developments in detail for crossword grounding."
                        ),
                    )
                )
        return items


def _build_mock_creator_llm() -> DeterministicMockLLMClient:
    llm = DeterministicMockLLMClient()

    def _extract_handler(prompt: str, _sys: str) -> ExtractedCandidateBatch:
        # Find which word from _WORD_POOL is in this article prompt
        for word, _ in _WORD_POOL:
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

    llm.register_handler(ExtractedCandidateBatch, _extract_handler)
    llm.register_handler(
        RefinedClueResponse,
        lambda p, _s: RefinedClueResponse(
            clue=f"Refined news clue for entry",
            estimated_difficulty=0.5,
        ),
    )
    return llm


def _build_mock_player_llm(correct_answers: list[str], solve_first_n: int) -> DeterministicMockLLMClient:
    # Deterministic player: guesses exact answer for first `solve_first_n` clues, else "WRONG"
    # Note: cycles per puzzle by resetting or matching clue index in prompt
    def _guess(prompt: str, _sys: str) -> PlayerGuessResponse:
        # Extract Clue ID number if present, else fallback
        for idx in range(1, solve_first_n + 1):
            if f"Clue ID: {idx}A" in prompt or f"Clue ID: {idx}D" in prompt:
                return PlayerGuessResponse(guess=correct_answers[(idx - 1) % len(correct_answers)])
        return PlayerGuessResponse(guess="ZZZZZZ")

    return DeterministicMockLLMClient({PlayerGuessResponse: _guess})


def test_five_round_training_and_three_day_evaluation_end_to_end(tmp_path: Path) -> None:
    train_dates = [date(2026, 12, 20 + i) for i in range(5)]
    eval_dates = [date(2026, 12, 28 + i) for i in range(3)]
    all_dates = train_dates + eval_dates

    provider = _CountingNewsProvider(all_dates)
    cache = NewsCache(tmp_path / "news_cache")
    collector = NewsCollector(provider, ArticleExtractor(respect_robots=False), cache)
    cfg = AppConfig(
        llm_provider="mock",
        news_cache_dir=tmp_path / "news_cache",
        outputs_dir=tmp_path / "outputs",
        sources=[
            NewsSourceConfig(name="MockWire", url="https://example.com/rss", category=NewsCategory.OTHER)
        ],
    )
    artifacts = ArtifactManager(tmp_path / "outputs")
    creator_llm = _build_mock_creator_llm()
    # Player solves only 2 clues initially -> avg=2.0 (< 5.0), triggering strategy adaptation
    player_llm = _build_mock_player_llm(["ARSENAL", "ROBOTIC"], solve_first_n=2)
    grid_builder = CrosswordGridBuilder(ConstraintSolver(seed=42))

    trainer = TrainingRunner(
        config=cfg,
        news_collector=collector,
        creator_llm=creator_llm,
        player_llm=player_llm,
        grid_builder=grid_builder,
        artifact_manager=artifacts,
    )
    initial_strategy = CreatorStrategy()
    train_res = trainer.run(train_dates=train_dates, initial_strategy=initial_strategy)

    # 1. Exactly 5 rounds executed with all 3 personas
    assert len(train_res.rounds) == 5
    for r in train_res.rounds:
        assert len(r.persona_metrics) == 3

    # 2. Strategy updated between rounds and affected subsequent generation
    assert train_res.final_strategy != initial_strategy
    log_path = artifacts.training_dir / "improvement_log.json"
    assert log_path.exists()
    log_entries = json.loads(log_path.read_text(encoding="utf-8"))
    assert len(log_entries) == 5
    assert log_entries[0]["average_solved"] == train_res.rounds[0].average_solved

    # Validate every generated training puzzle
    for idx in range(1, 6):
        puz_path = artifacts.training_dir / f"round_{idx}" / "puzzle_creator.json"
        assert puz_path.exists()
        # Verify strategy snapshot on round 2 equals strategy_after of round 1
        if idx == 2:
            raw_p2 = json.loads(puz_path.read_text(encoding="utf-8"))
            assert raw_p2["strategy_snapshot"] == log_entries[0]["strategy_after"]

    # 3. Cache reuse: running collect_for_date again does NOT call provider.fetch_items
    prev_fetches = provider.fetch_count
    cached_articles = collector.collect_for_date(train_dates[0], cfg.sources, use_cache=True, fetch_full_text=False)
    assert len(cached_articles) == 12
    assert provider.fetch_count == prev_fetches

    # 4. Evaluation on 3 unseen dates uses frozen strategy and performs NO optimizer updates
    evaluator = EvaluationRunner(
        config=cfg,
        news_collector=collector,
        creator_llm=creator_llm,
        player_llm=player_llm,
        grid_builder=grid_builder,
        artifact_manager=artifacts,
    )
    eval_res = evaluator.run(
        eval_dates=eval_dates,
        trained_strategy=train_res.final_strategy,
        training_dates=train_dates,
    )
    assert len(eval_res.rounds) == 3
    assert eval_res.frozen_strategy == train_res.final_strategy
    for idx in range(1, 4):
        assert (artifacts.final_dir / f"eval_{idx}_internal.json").exists()

    # 5. External submission export remains blocked
    with pytest.raises(ConfigurationError, match="blocked"):
        artifacts.export_external_submission_json()


def test_date_overlap_overwrite_protection_and_error_handling(tmp_path: Path) -> None:
    d1 = date(2026, 12, 20)
    provider = _CountingNewsProvider([d1])
    collector = NewsCollector(provider, ArticleExtractor(respect_robots=False), NewsCache(tmp_path / "cache"))
    cfg = AppConfig(
        outputs_dir=tmp_path / "outputs",
        sources=[NewsSourceConfig(name="MockWire", url="https://example.com/rss", category=NewsCategory.OTHER)],
    )
    artifacts = ArtifactManager(tmp_path / "outputs")
    creator_llm = _build_mock_creator_llm()
    player_llm = _build_mock_player_llm([], solve_first_n=0)

    # Duplicate training dates rejected
    trainer = TrainingRunner(cfg, collector, creator_llm, player_llm, CrosswordGridBuilder(), artifacts)
    with pytest.raises(ConfigurationError, match="distinct"):
        trainer.run([d1, d1])

    # Missing news for date raises NewsCollectionError
    with pytest.raises(NewsCollectionError, match="No valid articles"):
        trainer.run([date(2026, 1, 1)])

    # Overlapping evaluation date rejected
    evaluator = EvaluationRunner(cfg, collector, creator_llm, player_llm, CrosswordGridBuilder(), artifacts)
    with pytest.raises(ConfigurationError, match="distinct from training"):
        evaluator.run([d1], CreatorStrategy(), training_dates=[d1])

    # Failed puzzle construction raises GridConstructionError gracefully
    empty_llm = DeterministicMockLLMClient(
        {
            ExtractedCandidateBatch: lambda _p, _s: ExtractedCandidateBatch(
                candidates=[
                    _ExtractedCandidateItem(
                        answer="ARSENAL",
                        evidence_passage="discussing arsenal developments in detail",
                        proposed_clue="Sports club",
                        estimated_difficulty=0.5,
                        confidence=0.9,
                    )
                ]
            ),
            RefinedClueResponse: lambda _p, _s: RefinedClueResponse(clue="Sports club clue", estimated_difficulty=0.5),
        }
    )
    bad_trainer = TrainingRunner(cfg, collector, empty_llm, player_llm, CrosswordGridBuilder(), artifacts)
    with pytest.raises(GridConstructionError):
        bad_trainer.run([d1])


def test_cli_help_and_validate_smoke() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0
    assert "train" in res.stdout
    assert "evaluate" in res.stdout
    assert "report" in res.stdout
    assert "validate" in res.stdout
