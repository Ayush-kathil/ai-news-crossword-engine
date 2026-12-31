"""Difficulty pattern analyzer distinguishing sparse data from reliable signals."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.agents.information_access import PERSONA_POLICIES
from src.core.schemas import PersonaType
from src.evaluation.performance_tracker import RoundPerformanceReport


class DifficultyReport(BaseModel):
    """Structured difficulty diagnosis derived from observed gameplay."""

    insufficient_evidence: bool
    consistently_difficult_clues: list[str] = Field(default_factory=list)
    immediately_solved_clues: list[str] = Field(default_factory=list)
    high_miss_rate_clues: list[str] = Field(default_factory=list)
    persona_disparity: int = Field(ge=0)
    give_up_personas: list[PersonaType] = Field(default_factory=list)
    context_restriction_misses: int = Field(ge=0)
    in_category_misses: int = Field(ge=0)
    diagnosis_summary: str


class DifficultyAnalyzer:
    """Identifies difficulty patterns without treating single misses as conclusive."""

    MIN_CLUE_OBSERVATIONS = 2
    MIN_TOTAL_ATTEMPTS_FOR_LEARNING = 6
    MIN_PERSONAS_FOR_LEARNING = 2

    def analyze(self, report: RoundPerformanceReport) -> DifficultyReport:
        """Analyze *report* for clue difficulty, persona disparity, and context effects."""
        total_attempts = sum(m.total_attempts for m in report.persona_metrics.values())
        insufficient = (
            len(report.persona_metrics) < self.MIN_PERSONAS_FOR_LEARNING
            or total_attempts < self.MIN_TOTAL_ATTEMPTS_FOR_LEARNING
        )

        difficult: list[str] = []
        easy: list[str] = []
        high_miss: list[str] = []

        context_misses = 0
        in_cat_misses = 0

        for cm in report.clue_metrics:
            if cm.observations >= self.MIN_CLUE_OBSERVATIONS:
                if len(cm.missed_by) >= 2 and len(cm.solved_by) == 0:
                    difficult.append(cm.clue_id)
                if len(cm.solved_by) >= 2 and len(cm.missed_by) == 0:
                    easy.append(cm.clue_id)
                if cm.miss_rate >= 0.67:
                    high_miss.append(cm.clue_id)

            if cm.topic is not None:
                for p in cm.missed_by:
                    allowed = PERSONA_POLICIES[p].allowed_full_categories
                    if cm.topic in allowed:
                        in_cat_misses += 1
                    else:
                        context_misses += 1

        solve_counts = [m.solved_count for m in report.persona_metrics.values()]
        disparity = (max(solve_counts) - min(solve_counts)) if solve_counts else 0
        give_ups = [p for p, m in report.persona_metrics.items() if m.gave_up]

        if insufficient:
            summary = (
                f"Insufficient observations ({total_attempts} attempts across "
                f"{len(report.persona_metrics)} persona(s)) to infer reliable difficulty patterns."
            )
        else:
            parts = [
                f"avg_solved={report.average_solved:.2f} ({report.observed_difficulty})",
                f"disparity={disparity}",
                f"give_ups={len(give_ups)}",
                f"in_category_misses={in_cat_misses}",
                f"out_of_category_misses={context_misses}",
            ]
            summary = "; ".join(parts)

        return DifficultyReport(
            insufficient_evidence=insufficient,
            consistently_difficult_clues=difficult,
            immediately_solved_clues=easy,
            high_miss_rate_clues=high_miss,
            persona_disparity=disparity,
            give_up_personas=give_ups,
            context_restriction_misses=context_misses,
            in_category_misses=in_cat_misses,
            diagnosis_summary=summary,
        )
