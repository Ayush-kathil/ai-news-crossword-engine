"""Automated five-round self-improving training pipeline."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel

from src.core.config import AppConfig
from src.core.exceptions import ConfigurationError
from src.core.llm_client import LLMClient
from src.core.logging import get_logger
from src.core.schemas import CreatorStrategy
from src.crossword.grid_builder import CrosswordGridBuilder
from src.evaluation.analytics import ExperimentSummary, compute_experiment_summary
from src.evaluation.difficulty_analyzer import DifficultyAnalyzer
from src.evaluation.performance_tracker import PerformanceTracker, RoundPerformanceReport
from src.intelligence.clue_generator import ClueGenerator
from src.intelligence.entity_extractor import EntityExtractor
from src.learning.adaptive_optimizer import AdaptiveOptimizer
from src.learning.learning_history import LearningHistory
from src.news.collector import NewsCollector
from src.pipeline.experiment_manager import (
    build_puzzle_for_date,
    run_all_personas,
    validate_distinct_dates,
)
from src.storage.artifact_manager import ArtifactManager

logger = get_logger("pipeline.training_runner")


class TrainingRunResult(BaseModel):
    """Complete output of a multi-round automated training run."""

    rounds: list[RoundPerformanceReport]
    final_strategy: CreatorStrategy
    summary: ExperimentSummary


class TrainingRunner:
    """Executes sequential training rounds with autonomous strategy adaptation."""

    def __init__(
        self,
        config: AppConfig,
        news_collector: NewsCollector,
        creator_llm: LLMClient,
        player_llm: LLMClient,
        grid_builder: CrosswordGridBuilder,
        artifact_manager: ArtifactManager,
        performance_tracker: PerformanceTracker | None = None,
        difficulty_analyzer: DifficultyAnalyzer | None = None,
        optimizer: AdaptiveOptimizer | None = None,
    ) -> None:
        self._config = config
        self._news = news_collector
        self._extractor = EntityExtractor(creator_llm)
        self._clue_gen = ClueGenerator(creator_llm)
        self._player_llm = player_llm
        self._grid_builder = grid_builder
        self._artifacts = artifact_manager
        self._tracker = performance_tracker or PerformanceTracker()
        self._analyzer = difficulty_analyzer or DifficultyAnalyzer()
        self._optimizer = optimizer or AdaptiveOptimizer()

    def run(
        self,
        train_dates: list[date],
        initial_strategy: CreatorStrategy | None = None,
        overwrite: bool = False,
    ) -> TrainingRunResult:
        """Run sequential training across *train_dates* and persist all artifacts."""
        if not train_dates:
            raise ConfigurationError("train_dates must not be empty.")
        validate_distinct_dates(train_dates, "training")

        strategy = (initial_strategy or CreatorStrategy()).model_copy(deep=True)
        history = LearningHistory()
        round_reports: list[RoundPerformanceReport] = []

        self._artifacts.save_training_manifest(
            [d.isoformat() for d in train_dates], overwrite=True
        )

        for idx, puzzle_date in enumerate(train_dates, start=1):
            puzzle_id = f"train_r{idx}_{puzzle_date.isoformat()}"
            logger.info("Starting training round %d/%d for %s", idx, len(train_dates), puzzle_date)

            articles, puzzle = build_puzzle_for_date(
                puzzle_date=puzzle_date,
                puzzle_id=puzzle_id,
                strategy=strategy,
                config=self._config,
                news_collector=self._news,
                entity_extractor=self._extractor,
                clue_generator=self._clue_gen,
                grid_builder=self._grid_builder,
            )

            persona_results = run_all_personas(puzzle, articles, self._player_llm)
            perf = self._tracker.evaluate_round(
                round_number=idx,
                puzzle_date=puzzle_date,
                puzzle_id=puzzle_id,
                persona_results=persona_results,
                player_view=puzzle.to_player_view(),
            )
            diff = self._analyzer.analyze(perf)
            decision = self._optimizer.optimize(strategy, perf, diff)

            self._artifacts.save_training_round(
                round_number=idx,
                puzzle=puzzle,
                persona_results=persona_results,
                performance=perf,
                difficulty=diff,
                decision=decision,
                overwrite=overwrite,
            )

            history.record_round(perf, diff, decision)
            round_reports.append(perf)
            strategy = decision.strategy_after
            self._artifacts.save_final_strategy(strategy, overwrite=True)

        log_path = self._artifacts.training_dir / "improvement_log.json"
        if log_path.exists() and not overwrite:
            raise ConfigurationError(
                f"Improvement log already exists at {log_path}. Pass overwrite=True to replace."
            )
        history.save(log_path)

        summary = compute_experiment_summary(round_reports, history.entries)
        self._artifacts.save_experiment_summary(summary, overwrite=True)

        return TrainingRunResult(
            rounds=round_reports,
            final_strategy=strategy,
            summary=summary,
        )
