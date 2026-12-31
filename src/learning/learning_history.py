"""Programmatic improvement log persistence (outputs/training/improvement_log.json)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from pydantic import BaseModel, Field

from src.core.schemas import CreatorStrategy
from src.evaluation.difficulty_analyzer import DifficultyReport
from src.evaluation.performance_tracker import RoundPerformanceReport
from src.learning.adaptive_optimizer import OptimizationDecision


class ImprovementLogEntry(BaseModel):
    """Structured per-round entry persisted to improvement_log.json."""

    round_number: int = Field(ge=1)
    news_date: date
    puzzle_id: str
    persona_solve_counts: dict[str, int]
    average_solved: float
    target_attainment_rate: float
    target_comparison: str
    observed_difficulty: str
    difficulty_observations: list[str]
    strategy_before: CreatorStrategy
    strategy_after: CreatorStrategy
    parameter_deltas: dict[str, float]
    reason_for_change: str
    supporting_evidence: str


class LearningHistory:
    """Collects and persists per-round improvement log entries."""

    def __init__(self) -> None:
        self._entries: list[ImprovementLogEntry] = []

    @property
    def entries(self) -> list[ImprovementLogEntry]:
        return list(self._entries)

    def record_round(
        self,
        performance: RoundPerformanceReport,
        difficulty: DifficultyReport,
        decision: OptimizationDecision,
    ) -> ImprovementLogEntry:
        """Create and append an ImprovementLogEntry from actual round outputs."""
        if performance.within_target_band:
            target_cmp = "within_target_[5,6]"
        elif performance.average_solved < 5.0:
            target_cmp = f"below_target_by_{5.0 - performance.average_solved:.2f}"
        else:
            target_cmp = f"above_target_by_{performance.average_solved - 6.0:.2f}"

        observations: list[str] = []
        if difficulty.consistently_difficult_clues:
            observations.append(
                f"Difficult clues: {', '.join(difficulty.consistently_difficult_clues)}"
            )
        if difficulty.immediately_solved_clues:
            observations.append(
                f"Immediately solved clues: {', '.join(difficulty.immediately_solved_clues)}"
            )
        if difficulty.give_up_personas:
            observations.append(
                f"Gave up: {', '.join(p.value for p in difficulty.give_up_personas)}"
            )
        if not observations:
            observations.append(difficulty.diagnosis_summary)

        entry = ImprovementLogEntry(
            round_number=performance.round_number,
            news_date=performance.puzzle_date,
            puzzle_id=performance.puzzle_id,
            persona_solve_counts={
                p.value: m.solved_count for p, m in performance.persona_metrics.items()
            },
            average_solved=performance.average_solved,
            target_attainment_rate=performance.target_attainment_rate,
            target_comparison=target_cmp,
            observed_difficulty=performance.observed_difficulty,
            difficulty_observations=observations,
            strategy_before=decision.strategy_before,
            strategy_after=decision.strategy_after,
            parameter_deltas=decision.parameter_deltas,
            reason_for_change=decision.reason_for_change,
            supporting_evidence=decision.supporting_evidence,
        )
        self._entries.append(entry)
        return entry

    def save(self, path: Path) -> Path:
        """Write improvement log entries as JSON to *path*."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [e.model_dump(mode="json") for e in self._entries]
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path
