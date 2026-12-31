"""Honest experiment analytics comparing rounds, personas, and target attainment."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.core.schemas import CreatorStrategy, PersonaType
from src.evaluation.performance_tracker import RoundPerformanceReport
from src.learning.learning_history import ImprovementLogEntry


class PersonaAggregateStats(BaseModel):
    """Aggregate statistics for a single persona across multiple rounds."""

    persona: PersonaType
    mean_solved: float
    min_solved: int
    max_solved: int
    give_up_count: int
    target_hits: int
    rounds_played: int


class ExperimentSummary(BaseModel):
    """Comprehensive, honest summary of a multi-round training experiment."""

    total_rounds: int
    round_averages: list[float]
    overall_mean_solved: float
    overall_target_attainment_pct: float
    persona_stats: dict[PersonaType, PersonaAggregateStats]
    first_round_avg: float
    last_round_avg: float
    absolute_avg_delta: float
    target_distance_first: float
    target_distance_last: float
    measurable_improvement: bool
    performance_declined: bool
    consistent_across_all_personas: bool
    strategy_trajectory: list[CreatorStrategy] = Field(default_factory=list)
    honest_assessment: str


def compute_experiment_summary(
    rounds: list[RoundPerformanceReport],
    log_entries: list[ImprovementLogEntry] | None = None,
) -> ExperimentSummary:
    """Compute honest before/after analytics across training rounds."""
    if not rounds:
        raise ValueError("Cannot compute experiment summary from empty rounds.")

    target_mid = 5.5
    round_avgs = [r.average_solved for r in rounds]
    overall_mean = round(sum(round_avgs) / len(round_avgs), 4)

    total_persona_rounds = 0
    total_target_hits = 0
    by_persona: dict[PersonaType, list[tuple[int, bool, bool]]] = {}

    for r in rounds:
        for p, m in r.persona_metrics.items():
            total_persona_rounds += 1
            if m.within_target:
                total_target_hits += 1
            by_persona.setdefault(p, []).append(
                (m.solved_count, m.gave_up, m.within_target)
            )

    attainment_pct = round(
        (total_target_hits / max(total_persona_rounds, 1)) * 100.0, 2
    )

    persona_stats: dict[PersonaType, PersonaAggregateStats] = {}
    for p, records in by_persona.items():
        counts = [rec[0] for rec in records]
        persona_stats[p] = PersonaAggregateStats(
            persona=p,
            mean_solved=round(sum(counts) / len(counts), 4),
            min_solved=min(counts),
            max_solved=max(counts),
            give_up_count=sum(1 for rec in records if rec[1]),
            target_hits=sum(1 for rec in records if rec[2]),
            rounds_played=len(records),
        )

    first_avg = rounds[0].average_solved
    last_avg = rounds[-1].average_solved
    abs_delta = round(last_avg - first_avg, 4)
    dist_first = round(abs(first_avg - target_mid), 4)
    dist_last = round(abs(last_avg - target_mid), 4)

    # Measurable improvement means moving strictly closer to the 5-6 target midpoint
    # (or improving target attainment rate when starting at the same distance).
    improved = (dist_last < dist_first) or (
        dist_last == dist_first
        and rounds[-1].target_attainment_rate > rounds[0].target_attainment_rate
    )
    declined = dist_last > dist_first

    # Check consistency across all three personas (each moved closer to [5,6] or stayed in [5,6])
    consistent = True
    if len(rounds) < 2:
        consistent = False
    else:
        for p in by_persona:
            s_first = rounds[0].persona_metrics[p].solved_count
            s_last = rounds[-1].persona_metrics[p].solved_count
            d_first = abs(s_first - target_mid)
            d_last = abs(s_last - target_mid)
            if d_last > d_first:
                consistent = False
                break

    if declined:
        assessment = (
            f"Performance declined relative to target midpoint 5.5 "
            f"(distance increased from {dist_first:.2f} to {dist_last:.2f})."
        )
    elif improved and consistent:
        assessment = (
            f"Measurable improvement observed across all personas "
            f"(target distance reduced from {dist_first:.2f} to {dist_last:.2f})."
        )
    elif improved:
        assessment = (
            f"Aggregate performance moved closer to target "
            f"(distance {dist_first:.2f} -> {dist_last:.2f}), though not uniformly across all personas."
        )
    else:
        assessment = (
            f"No measurable improvement relative to target midpoint "
            f"(distance remained {dist_first:.2f} -> {dist_last:.2f})."
        )

    trajectory: list[CreatorStrategy] = []
    if log_entries:
        trajectory = [log_entries[0].strategy_before] + [
            e.strategy_after for e in log_entries
        ]

    return ExperimentSummary(
        total_rounds=len(rounds),
        round_averages=round_avgs,
        overall_mean_solved=overall_mean,
        overall_target_attainment_pct=attainment_pct,
        persona_stats=persona_stats,
        first_round_avg=first_avg,
        last_round_avg=last_avg,
        absolute_avg_delta=abs_delta,
        target_distance_first=dist_first,
        target_distance_last=dist_last,
        measurable_improvement=improved,
        performance_declined=declined,
        consistent_across_all_personas=consistent,
        strategy_trajectory=trajectory,
        honest_assessment=assessment,
    )
