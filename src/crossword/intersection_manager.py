"""Grid geometry, boundary checks, and letter-intersection rules."""

from __future__ import annotations

from dataclasses import dataclass

from src.core.schemas import CandidateAnswer, Direction

GRID_SIZE = 9
REQUIRED_WORDS = 8
BLACK_CELL = "#"


@dataclass(frozen=True)
class PlacedWord:
    """Internal representation of a word placed on the 9x9 grid."""

    candidate: CandidateAnswer
    row: int
    col: int
    direction: Direction

    @property
    def answer(self) -> str:
        return self.candidate.answer

    def cells(self) -> list[tuple[int, int, str]]:
        """Return list of (row, col, char) coordinates occupied by this word."""
        dr = 0 if self.direction == Direction.ACROSS else 1
        dc = 1 if self.direction == Direction.ACROSS else 0
        return [
            (self.row + i * dr, self.col + i * dc, ch)
            for i, ch in enumerate(self.answer)
        ]


def empty_grid(size: int = GRID_SIZE) -> list[list[str]]:
    """Create a fresh *size* x *size* grid filled with BLACK_CELL."""
    return [[BLACK_CELL for _ in range(size)] for _ in range(size)]


def clone_grid(grid: list[list[str]]) -> list[list[str]]:
    """Return a deep copy of a 2D character grid."""
    return [row[:] for row in grid]


def count_intersections(
    grid: list[list[str]],
    word: str,
    row: int,
    col: int,
    direction: Direction,
    occupied_directions: dict[tuple[int, int], set[Direction]],
) -> int | None:
    """Check if *word* can be legally placed at *(row, col, direction)*.

    Returns the number of valid perpendicular intersections if legal, or None if invalid.
    """
    length = len(word)
    if length < 3 or length > GRID_SIZE:
        return None
    if row < 0 or col < 0:
        return None

    dr = 0 if direction == Direction.ACROSS else 1
    dc = 1 if direction == Direction.ACROSS else 0

    end_r = row + (length - 1) * dr
    end_c = col + (length - 1) * dc
    if end_r >= GRID_SIZE or end_c >= GRID_SIZE:
        return None

    # Cell immediately before start and immediately after end must be empty or out of bounds.
    before_r, before_c = row - dr, col - dc
    if 0 <= before_r < GRID_SIZE and 0 <= before_c < GRID_SIZE:
        if grid[before_r][before_c] != BLACK_CELL:
            return None

    after_r, after_c = row + length * dr, col + length * dc
    if 0 <= after_r < GRID_SIZE and 0 <= after_c < GRID_SIZE:
        if grid[after_r][after_c] != BLACK_CELL:
            return None

    # Perpendicular offsets
    p_dr, p_dc = (1, 0) if direction == Direction.ACROSS else (0, 1)
    intersections = 0

    for i, ch in enumerate(word):
        r = row + i * dr
        c = col + i * dc
        existing = grid[r][c]
        cell_dirs = occupied_directions.get((r, c), set())

        if direction in cell_dirs:
            # Cannot overlap a word in the same direction.
            return None

        if existing != BLACK_CELL:
            if existing != ch:
                return None
            intersections += 1
        else:
            # Empty cell: ensure no parallel adjacent letters touch without forming a crossing.
            for sign in (-1, 1):
                nr, nc = r + sign * p_dr, c + sign * p_dc
                if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
                    if grid[nr][nc] != BLACK_CELL:
                        return None

    return intersections


def apply_placement(
    grid: list[list[str]],
    occupied_directions: dict[tuple[int, int], set[Direction]],
    placement: PlacedWord,
) -> list[tuple[int, int, str]]:
    """Mutate *grid* and *occupied_directions* to place *placement*, returning newly written cells."""
    written: list[tuple[int, int, str]] = []
    for r, c, ch in placement.cells():
        if grid[r][c] == BLACK_CELL:
            grid[r][c] = ch
            written.append((r, c, BLACK_CELL))
        occupied_directions.setdefault((r, c), set()).add(placement.direction)
    return written


def revert_placement(
    grid: list[list[str]],
    occupied_directions: dict[tuple[int, int], set[Direction]],
    placement: PlacedWord,
    written: list[tuple[int, int, str]],
) -> None:
    """Undo a placement during backtracking."""
    for r, c, prev in written:
        grid[r][c] = prev
    for r, c, _ in placement.cells():
        dirs = occupied_directions.get((r, c))
        if dirs is not None:
            dirs.discard(placement.direction)
            if not dirs:
                occupied_directions.pop((r, c), None)
