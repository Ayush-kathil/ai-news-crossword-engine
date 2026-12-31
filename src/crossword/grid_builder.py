"""High-level builder assembling validated CreatorPuzzleRecord instances."""

from __future__ import annotations

from datetime import date, datetime, timezone

from src.core.schemas import CandidateAnswer, CreatorPuzzleRecord, CreatorStrategy
from src.crossword.constraint_solver import ConstraintSolver
from src.crossword.numbering import assign_crossword_numbers
from src.crossword.puzzle_validator import validate_puzzle


class CrosswordGridBuilder:
    """Builds and validates a 9x9, 8-word CreatorPuzzleRecord from candidates."""

    def __init__(self, solver: ConstraintSolver | None = None) -> None:
        self._solver = solver or ConstraintSolver()

    def build(
        self,
        candidates: list[CandidateAnswer],
        strategy: CreatorStrategy,
        puzzle_date: date,
        puzzle_id: str,
    ) -> CreatorPuzzleRecord:
        """Solve placement, assign standard numbering, validate, and return CreatorPuzzleRecord."""
        result = self._solver.solve(candidates)
        entries = assign_crossword_numbers(result.placements)
        puzzle = CreatorPuzzleRecord(
            puzzle_id=puzzle_id,
            puzzle_date=puzzle_date,
            grid=result.grid,
            entries=entries,
            strategy_snapshot=strategy.model_copy(deep=True),
            created_at=datetime.now(timezone.utc),
        )
        validate_puzzle(puzzle)
        return puzzle
