"""CreatorStrategy parameter bounds and clamping utilities."""

from __future__ import annotations

from src.core.schemas import CreatorStrategy

STRATEGY_BOUNDS: dict[str, tuple[float, float]] = {
    "target_familiarity": (0.10, 0.95),
    "clue_specificity": (0.10, 0.95),
    "clue_complexity": (0.10, 0.95),
    "topic_balance_weight": (0.00, 1.00),
    "prefer_shorter_answers": (0.00, 1.00),
    "min_confidence": (0.30, 0.95),
}


def clamp_strategy(strategy: CreatorStrategy) -> CreatorStrategy:
    """Return a copy of *strategy* with all parameters clamped within valid bounds."""
    updates: dict[str, float] = {}
    for field_name, (low, high) in STRATEGY_BOUNDS.items():
        val = float(getattr(strategy, field_name))
        updates[field_name] = round(max(low, min(high, val)), 4)
    return strategy.model_copy(update=updates)


def compute_strategy_deltas(
    before: CreatorStrategy,
    after: CreatorStrategy,
) -> dict[str, float]:
    """Compute exact per-parameter changes from *before* to *after*."""
    deltas: dict[str, float] = {}
    for field_name in STRATEGY_BOUNDS:
        diff = round(float(getattr(after, field_name)) - float(getattr(before, field_name)), 4)
        if diff != 0.0:
            deltas[field_name] = diff
    return deltas
