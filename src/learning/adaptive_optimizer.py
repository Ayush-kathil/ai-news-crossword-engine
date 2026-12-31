"""Deterministic, bounded adaptive optimizer for CreatorStrategy."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.core.schemas import CreatorStrategy
from src.evaluation.difficulty_analyzer import DifficultyReport
from src.evaluation.performance_tracker import RoundPerformanceReport
from src.learning.strategy import clamp_strategy, compute_strategy_deltas


class OptimizationDecision(BaseModel):
    """Explainable record of a single round's strategy update decision."""

    strategy_before: CreatorStrategy
    strategy_after: CreatorStrategy
    parameter_deltas: dict[str, float] = Field(default_factory=dict)
    reason_for_change: str
    supporting_evidence: str


class AdaptiveOptimizer:
    """Bounded heuristic controller tuning CreatorStrategy from gameplay behaviour only."""

    TARGET_MIDPOINT = 5.5
    MAX_STEP = 0.10
    MIN_STEP = 0.03

    def optimize(
        self,
        current_strategy: CreatorStrategy,
        performance: RoundPerformanceReport,
        difficulty: DifficultyReport,
    ) -> OptimizationDecision:
        """Compute an updated CreatorStrategy using only observed gameplay metrics."""
        before = current_strategy.model_copy(deep=True)

        if difficulty.insufficient_evidence:
            return OptimizationDecision(
                strategy_before=before,
                strategy_after=before.model_copy(deep=True),
                parameter_deltas={},
                reason_for_change="No parameter changes applied due to insufficient gameplay evidence.",
                supporting_evidence=difficulty.diagnosis_summary,
            )

        avg = performance.average_solved
        error = self.TARGET_MIDPOINT - avg  # positive => too hard; negative => too easy

        # If within target band [5.0, 6.0] and disparity is low, keep strategy stable.
        if performance.within_target_band and difficulty.persona_disparity <= 1:
            return OptimizationDecision(
                strategy_before=before,
                strategy_after=before.model_copy(deep=True),
                parameter_deltas={},
                reason_for_change=(
                    "Average solve count is within the 5-6 target band with low persona disparity; "
                    "maintaining current strategy."
                ),
                supporting_evidence=difficulty.diagnosis_summary,
            )

        step = min(self.MAX_STEP, max(self.MIN_STEP, 0.04 * abs(error)))
        updates: dict[str, float] = {}
        reasons: list[str] = []

        if avg < 5.0:
            # Too hard: make answers more familiar, clues more specific & less complex.
            updates["target_familiarity"] = before.target_familiarity + step
            updates["clue_specificity"] = before.clue_specificity + (0.8 * step)
            updates["clue_complexity"] = before.clue_complexity - (0.8 * step)
            reasons.append(
                f"Average solved ({avg:.2f}) is below target 5.0; increasing familiarity/specificity "
                f"and reducing clue complexity."
            )
            if difficulty.give_up_personas:
                updates["prefer_shorter_answers"] = before.prefer_shorter_answers + (0.5 * step)
                updates["min_confidence"] = before.min_confidence + (0.3 * step)
                reasons.append(
                    f"{len(difficulty.give_up_personas)} persona(s) gave up; favoring shorter, higher-confidence answers."
                )
        elif avg > 6.0:
            # Too easy: make answers less obvious and clues slightly more challenging.
            updates["target_familiarity"] = before.target_familiarity - step
            updates["clue_specificity"] = before.clue_specificity - (0.8 * step)
            updates["clue_complexity"] = before.clue_complexity + (0.8 * step)
            updates["prefer_shorter_answers"] = before.prefer_shorter_answers - (0.5 * step)
            reasons.append(
                f"Average solved ({avg:.2f}) exceeds target 6.0; reducing familiarity/specificity "
                f"and increasing clue complexity."
            )

        if difficulty.persona_disparity >= 2:
            # Spread across personas is wide; increase topic balance weight.
            updates["topic_balance_weight"] = before.topic_balance_weight + 0.05
            reasons.append(
                f"Persona disparity ({difficulty.persona_disparity}) is high; increasing topic_balance_weight."
            )

        candidate_after = before.model_copy(update=updates)
        after = clamp_strategy(candidate_after)
        deltas = compute_strategy_deltas(before, after)

        if not deltas:
            reason_text = "Strategy parameters already at bounds; no further adjustment possible."
        else:
            reason_text = " ".join(reasons)

        return OptimizationDecision(
            strategy_before=before,
            strategy_after=after,
            parameter_deltas=deltas,
            reason_for_change=reason_text,
            supporting_evidence=difficulty.diagnosis_summary,
        )
