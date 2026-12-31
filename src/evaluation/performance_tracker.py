"""Deterministic performance tracking across personas and clues without answer-key access."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field

from src.core.schemas import (
    NewsCategory,
    PersonaPlayResult,
    PersonaType,
    PlayerPuzzleView,
)


class PersonaPerformanceMetrics(BaseModel):
    """Per-persona performance summary for a single puzzle round."""

    persona: PersonaType
    solved_count: int = Field(ge=0)
    incorrect_guesses: int = Field(ge=0)
    total_attempts: int = Field(ge=0)
    max_consecutive_misses: int = Field(ge=0)
    gave_up: bool
    give_up_threshold: int = Field(ge=1)
    solved_clue_ids: list[str] = Field(default_factory=list)
    unsolved_clue_ids: list[str] = Field(default_factory=list)
    within_target: bool


class CluePerformanceMetrics(BaseModel):
    """Aggregated clue-level solving metrics across all personas."""

    clue_id: str
    topic: NewsCategory | None = None
    length: int | None = None
    observations: int = Field(ge=0)
    solved_by: list[PersonaType] = Field(default_factory=list)
    missed_by: list[PersonaType] = Field(default_factory=list)
    miss_rate: float = Field(ge=0.0, le=1.0)


class RoundPerformanceReport(BaseModel):
    """Complete performance report for a single round (strictly answer-key free)."""

    round_number: int = Field(ge=1)
    puzzle_date: date
    puzzle_id: str
    persona_metrics: dict[PersonaType, PersonaPerformanceMetrics]
    clue_metrics: list[CluePerformanceMetrics]
    average_solved: float = Field(ge=0.0, le=8.0)
    target_attainment_rate: float = Field(ge=0.0, le=1.0)
    within_target_band: bool
    observed_difficulty: str


class PerformanceTracker:
    """Tracks persona-level and clue-level gameplay metrics without accessing answers."""

    TARGET_MIN = 5
    TARGET_MAX = 6

    def evaluate_round(
        self,
        round_number: int,
        puzzle_date: date,
        puzzle_id: str,
        persona_results: list[PersonaPlayResult],
        player_view: PlayerPuzzleView | None = None,
    ) -> RoundPerformanceReport:
        """Aggregate *persona_results* into a RoundPerformanceReport."""
        if not persona_results:
            raise ValueError("persona_results must not be empty.")

        clue_meta = (
            {c.clue_id: c for c in player_view.clues}
            if player_view is not None
            else {}
        )
        all_clue_ids = list(clue_meta.keys())

        persona_metrics: dict[PersonaType, PersonaPerformanceMetrics] = {}
        clue_attempts: dict[str, dict[str, list[PersonaType]]] = {}

        for cid in all_clue_ids:
            clue_attempts[cid] = {"solved": [], "missed": []}

        for res in persona_results:
            solved_ids = [a.clue_id for a in res.attempts if a.is_correct]
            attempted_missed = [a.clue_id for a in res.attempts if not a.is_correct]
            # Unattempted clues (after give-up) are also unsolved for this persona.
            attempted_set = {a.clue_id for a in res.attempts}
            unattempted = [cid for cid in all_clue_ids if cid not in attempted_set]
            unsolved_ids = attempted_missed + unattempted

            for att in res.attempts:
                bucket = clue_attempts.setdefault(
                    att.clue_id, {"solved": [], "missed": []}
                )
                if att.is_correct:
                    bucket["solved"].append(res.persona)
                else:
                    bucket["missed"].append(res.persona)

            persona_metrics[res.persona] = PersonaPerformanceMetrics(
                persona=res.persona,
                solved_count=res.solved_count,
                incorrect_guesses=len(attempted_missed),
                total_attempts=len(res.attempts),
                max_consecutive_misses=res.max_consecutive_misses,
                gave_up=res.gave_up,
                give_up_threshold=res.give_up_threshold,
                solved_clue_ids=solved_ids,
                unsolved_clue_ids=unsolved_ids,
                within_target=self.TARGET_MIN <= res.solved_count <= self.TARGET_MAX,
            )

        clue_metrics: list[CluePerformanceMetrics] = []
        for cid, bucket in clue_attempts.items():
            obs = len(bucket["solved"]) + len(bucket["missed"])
            miss_rate = (len(bucket["missed"]) / obs) if obs > 0 else 0.0
            meta = clue_meta.get(cid)
            clue_metrics.append(
                CluePerformanceMetrics(
                    clue_id=cid,
                    topic=meta.topic if meta else None,
                    length=meta.length if meta else None,
                    observations=obs,
                    solved_by=bucket["solved"],
                    missed_by=bucket["missed"],
                    miss_rate=round(miss_rate, 4),
                )
            )

        avg_solved = sum(m.solved_count for m in persona_metrics.values()) / len(persona_metrics)
        target_hits = sum(1 for m in persona_metrics.values() if m.within_target)
        attainment = target_hits / len(persona_metrics)

        if avg_solved < float(self.TARGET_MIN):
            difficulty_label = "too_hard"
        elif avg_solved > float(self.TARGET_MAX):
            difficulty_label = "too_easy"
        else:
            difficulty_label = "on_target"

        return RoundPerformanceReport(
            round_number=round_number,
            puzzle_date=puzzle_date,
            puzzle_id=puzzle_id,
            persona_metrics=persona_metrics,
            clue_metrics=clue_metrics,
            average_solved=round(avg_solved, 4),
            target_attainment_rate=round(attainment, 4),
            within_target_band=float(self.TARGET_MIN) <= avg_solved <= float(self.TARGET_MAX),
            observed_difficulty=difficulty_label,
        )
