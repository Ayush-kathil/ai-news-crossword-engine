"""Final evaluation pipeline using frozen learned CreatorStrategy on unseen news dates."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel

from src.core.config import AppConfig
from src.core.exceptions import ConfigurationError
from src.core.llm_client import LLMClient
from src.core.logging import get_logger
from src.core.schemas import CreatorStrategy
from src.crossword.grid_builder import CrosswordGridBuilder
from src.evaluation.performance_tracker import PerformanceTracker, RoundPerformanceReport
from src.intelligence.clue_generator import ClueGenerator
from src.intelligence.entity_extractor import EntityExtractor
from src.news.cache import ensure_disjoint_dates
from src.news.collector import NewsCollector
from src.pipeline.experiment_manager import (
    build_puzzle_for_date,
    run_all_personas,
    validate_distinct_dates,
)
from src.storage.artifact_manager import ArtifactManager

logger = get_logger("pipeline.evaluation_runner")


class EvaluationRunResult(BaseModel):
    """Complete output of an unseen-date final evaluation run."""

    rounds: list[RoundPerformanceReport]
    frozen_strategy: CreatorStrategy


class EvaluationRunner:
    """Evaluates the frozen trained CreatorStrategy on unseen news dates."""

    def __init__(
        self,
        config: AppConfig,
        news_collector: NewsCollector,
        creator_llm: LLMClient,
        player_llm: LLMClient,
        grid_builder: CrosswordGridBuilder,
        artifact_manager: ArtifactManager,
        performance_tracker: PerformanceTracker | None = None,
    ) -> None:
        self._config = config
        self._news = news_collector
        self._extractor = EntityExtractor(creator_llm)
        self._clue_gen = ClueGenerator(creator_llm)
        self._player_llm = player_llm
        self._grid_builder = grid_builder
        self._artifacts = artifact_manager
        self._tracker = performance_tracker or PerformanceTracker()

    def run(
        self,
        eval_dates: list[date],
        trained_strategy: CreatorStrategy,
        training_dates: list[date],
        overwrite: bool = False,
    ) -> EvaluationRunResult:
        """Evaluate *trained_strategy* (frozen) across unseen *eval_dates*."""
        if not eval_dates:
            raise ConfigurationError("eval_dates must not be empty.")
        validate_distinct_dates(eval_dates, "evaluation")
        ensure_disjoint_dates(training_dates, eval_dates)

        frozen = trained_strategy.model_copy(deep=True)
        reports: list[RoundPerformanceReport] = []

        for idx, puzzle_date in enumerate(eval_dates, start=1):
            puzzle_id = f"final_{idx}_{puzzle_date.isoformat()}"
            logger.info("Evaluating frozen strategy on unseen date %s (%d/%d)", puzzle_date, idx, len(eval_dates))

            articles, puzzle = build_puzzle_for_date(
                puzzle_date=puzzle_date,
                puzzle_id=puzzle_id,
                strategy=frozen,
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
            self._artifacts.save_evaluation_day(
                day_index=idx,
                puzzle=puzzle,
                persona_results=persona_results,
                performance=perf,
                overwrite=overwrite,
            )
            reports.append(perf)

        self._artifacts.write_json(
            self._artifacts.final_dir / "evaluation_summary.json",
            {
                "frozen_strategy": frozen.model_dump(mode="json"),
                "rounds": [r.model_dump(mode="json") for r in reports],
            },
            overwrite=True,
        )
        return EvaluationRunResult(rounds=reports, frozen_strategy=frozen)
