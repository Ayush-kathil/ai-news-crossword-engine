"""Comprehensive structural validator for 9x9, 8-word connected crosswords."""

from __future__ import annotations

import re
from collections import deque

from src.core.exceptions import PuzzleValidationError
from src.core.schemas import CreatorPuzzleRecord, Direction
from src.crossword.intersection_manager import BLACK_CELL, GRID_SIZE, REQUIRED_WORDS

_ALPHA_RE = re.compile(r"^[A-Z]+$")


def validate_puzzle(puzzle: CreatorPuzzleRecord) -> None:
    """Validate all mandatory structural invariants of a constructed crossword puzzle."""
    grid = puzzle.grid
    entries = puzzle.entries

    # 1. Exact 9x9 dimensions
    if len(grid) != GRID_SIZE or any(len(row) != GRID_SIZE for row in grid):
        raise PuzzleValidationError(f"Grid must be exactly {GRID_SIZE}x{GRID_SIZE}.")

    # 2. Exactly 8 valid uppercase A-Z answers with no duplicates
    if len(entries) != REQUIRED_WORDS:
        raise PuzzleValidationError(
            f"Puzzle must contain exactly {REQUIRED_WORDS} answers, got {len(entries)}."
        )

    seen_answers: set[str] = set()
    for entry in entries:
        if not _ALPHA_RE.match(entry.answer):
            raise PuzzleValidationError(f"Answer '{entry.answer}' must be uppercase A-Z.")
        if entry.answer in seen_answers:
            raise PuzzleValidationError(f"Duplicate answer '{entry.answer}' found.")
        seen_answers.add(entry.answer)

    # 3. Exact coordinate, boundary, and grid-character consistency + intersection validity
    cell_to_entries: dict[tuple[int, int], list[int]] = {}
    occupied_dirs: dict[tuple[int, int], set[Direction]] = {}

    for idx, entry in enumerate(entries):
        dr = 0 if entry.direction == Direction.ACROSS else 1
        dc = 1 if entry.direction == Direction.ACROSS else 0
        length = len(entry.answer)

        end_r = entry.row + (length - 1) * dr
        end_c = entry.col + (length - 1) * dc
        if not (0 <= entry.row < GRID_SIZE and 0 <= entry.col < GRID_SIZE):
            raise PuzzleValidationError(f"Entry '{entry.clue_id}' starts out of bounds.")
        if not (0 <= end_r < GRID_SIZE and 0 <= end_c < GRID_SIZE):
            raise PuzzleValidationError(f"Entry '{entry.clue_id}' extends out of bounds.")

        # Check cells immediately before and after the word
        before_r, before_c = entry.row - dr, entry.col - dc
        if 0 <= before_r < GRID_SIZE and 0 <= before_c < GRID_SIZE:
            if grid[before_r][before_c] != BLACK_CELL:
                raise PuzzleValidationError(
                    f"Entry '{entry.clue_id}' is not bounded before its start cell."
                )
        after_r, after_c = entry.row + length * dr, entry.col + length * dc
        if 0 <= after_r < GRID_SIZE and 0 <= after_c < GRID_SIZE:
            if grid[after_r][after_c] != BLACK_CELL:
                raise PuzzleValidationError(
                    f"Entry '{entry.clue_id}' is not bounded after its end cell."
                )

        for i, expected_ch in enumerate(entry.answer):
            r = entry.row + i * dr
            c = entry.col + i * dc
            grid_ch = grid[r][c]
            if grid_ch != expected_ch:
                raise PuzzleValidationError(
                    f"Grid mismatch for '{entry.clue_id}' at ({r},{c}): "
                    f"expected '{expected_ch}', found '{grid_ch}'."
                )
            dirs = occupied_dirs.setdefault((r, c), set())
            if entry.direction in dirs:
                raise PuzzleValidationError(
                    f"Same-direction overlap at ({r},{c}) for '{entry.clue_id}'."
                )
            dirs.add(entry.direction)
            cell_to_entries.setdefault((r, c), []).append(idx)

    # 4. Single connected component via BFS over shared-cell adjacency
    adj: dict[int, set[int]] = {i: set() for i in range(len(entries))}
    for sharing in cell_to_entries.values():
        if len(sharing) > 1:
            for a in sharing:
                for b in sharing:
                    if a != b:
                        adj[a].add(b)

    visited: set[int] = set()
    queue: deque[int] = deque([0])
    while queue:
        curr = queue.popleft()
        if curr in visited:
            continue
        visited.add(curr)
        for nxt in adj[curr]:
            if nxt not in visited:
                queue.append(nxt)

    if len(visited) != len(entries):
        raise PuzzleValidationError(
            f"Crossword is disconnected: reached {len(visited)}/{len(entries)} words."
        )

    # 5. Standard top-to-bottom, left-to-right numbering
    expected_starts = sorted({(e.row, e.col) for e in entries})
    pos_to_num = {pos: n for n, pos in enumerate(expected_starts, start=1)}
    for entry in entries:
        expected_num = pos_to_num[(entry.row, entry.col)]
        expected_suffix = "A" if entry.direction == Direction.ACROSS else "D"
        expected_id = f"{expected_num}{expected_suffix}"
        if entry.number != expected_num or entry.clue_id != expected_id:
            raise PuzzleValidationError(
                f"Invalid numbering for ({entry.row},{entry.col}) {entry.direction.value}: "
                f"expected '{expected_id}', got '{entry.clue_id}'."
            )
