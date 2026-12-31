"""Deterministic CSP backtracking solver for 9x9, 8-word connected crosswords."""

from __future__ import annotations

import random
from dataclasses import dataclass

from src.core.exceptions import GridConstructionError
from src.core.schemas import CandidateAnswer, Direction
from src.crossword.intersection_manager import (
    GRID_SIZE,
    REQUIRED_WORDS,
    PlacedWord,
    apply_placement,
    clone_grid,
    count_intersections,
    empty_grid,
    revert_placement,
)


@dataclass
class SolverResult:
    """Output of a successful CSP crossword construction."""

    grid: list[list[str]]
    placements: list[PlacedWord]
    nodes_explored: int


class ConstraintSolver:
    """Backtracking CSP solver with MRV forward-checking and intersection heuristics."""

    def __init__(
        self,
        grid_size: int = GRID_SIZE,
        required_words: int = REQUIRED_WORDS,
        max_nodes: int = 25000,
        seed: int = 42,
    ) -> None:
        self._grid_size = grid_size
        self._required_words = required_words
        self._max_nodes = max_nodes
        self._seed = seed

    def solve(self, candidates: list[CandidateAnswer]) -> SolverResult:
        """Construct a connected *grid_size* x *grid_size* puzzle with *required_words*."""
        fitting: list[CandidateAnswer] = []
        seen_answers: set[str] = set()
        too_long_count = 0

        for cand in candidates:
            if cand.answer in seen_answers:
                continue
            if len(cand.answer) > self._grid_size:
                too_long_count += 1
                continue
            if len(cand.answer) < 3:
                continue
            seen_answers.add(cand.answer)
            fitting.append(cand)

        if len(fitting) < self._required_words:
            raise GridConstructionError(
                f"Insufficient fitting candidates: need {self._required_words}, "
                f"got {len(fitting)} (rejected {too_long_count} exceeding {self._grid_size}x{self._grid_size} bounds)."
            )

        # Rank candidates by letter-overlap potential with other candidates + original order.
        letter_sets = [set(c.answer) for c in fitting]
        overlap_scores: dict[str, int] = {}
        for idx, c in enumerate(fitting):
            overlap_scores[c.answer] = sum(
                len(letter_sets[idx] & letter_sets[j])
                for j in range(len(fitting))
                if j != idx
            )

        rng = random.Random(self._seed)
        indexed = list(enumerate(fitting))
        indexed.sort(
            key=lambda pair: (
                -overlap_scores[pair[1].answer],
                pair[0],
                rng.random(),
            )
        )
        ordered_candidates = [pair[1] for pair in indexed]

        grid = empty_grid(self._grid_size)
        occupied_dirs: dict[tuple[int, int], set[Direction]] = {}
        placements: list[PlacedWord] = []
        nodes_explored = 0
        max_depth = 0
        visited_states: set[tuple[str, frozenset[int]]] = set()

        def _grid_signature() -> str:
            return "".join("".join(row) for row in grid)

        def _anchor_moves(cand: CandidateAnswer) -> list[PlacedWord]:
            center = self._grid_size // 2
            moves: list[tuple[int, PlacedWord]] = []
            for direction in (Direction.ACROSS, Direction.DOWN):
                for r in range(self._grid_size):
                    for c in range(self._grid_size):
                        hits = count_intersections(
                            grid, cand.answer, r, c, direction, occupied_dirs
                        )
                        if hits is not None:
                            mid_r = r + (len(cand.answer) // 2 if direction == Direction.DOWN else 0)
                            mid_c = c + (len(cand.answer) // 2 if direction == Direction.ACROSS else 0)
                            dist = abs(mid_r - center) + abs(mid_c - center)
                            moves.append((dist, PlacedWord(cand, r, c, direction)))
            moves.sort(key=lambda item: (item[0], item[1].row, item[1].col, item[1].direction.value))
            return [m[1] for m in moves]

        def _intersecting_moves(cand: CandidateAnswer) -> list[tuple[int, PlacedWord]]:
            """Generate valid placements by anchoring on existing occupied grid cells."""
            word = cand.answer
            seen_moves: set[tuple[int, int, Direction]] = set()
            moves: list[tuple[int, PlacedWord]] = []

            for (cell_r, cell_c), dirs in occupied_dirs.items():
                if len(dirs) >= 2:
                    continue
                existing_dir = next(iter(dirs))
                target_dir = Direction.DOWN if existing_dir == Direction.ACROSS else Direction.ACROSS
                cell_ch = grid[cell_r][cell_c]
                dr = 0 if target_dir == Direction.ACROSS else 1
                dc = 1 if target_dir == Direction.ACROSS else 0

                for idx_in_word, ch in enumerate(word):
                    if ch != cell_ch:
                        continue
                    start_r = cell_r - idx_in_word * dr
                    start_c = cell_c - idx_in_word * dc
                    key = (start_r, start_c, target_dir)
                    if key in seen_moves:
                        continue
                    seen_moves.add(key)
                    hits = count_intersections(
                        grid, word, start_r, start_c, target_dir, occupied_dirs
                    )
                    if hits is not None and hits >= 1:
                        moves.append((hits, PlacedWord(cand, start_r, start_c, target_dir)))

            return moves

        def _backtrack(used_indices: set[int]) -> bool:
            nonlocal nodes_explored, max_depth
            depth = len(placements)
            if depth > max_depth:
                max_depth = depth
            if depth == self._required_words:
                return True
            if nodes_explored >= self._max_nodes:
                return False

            if depth > 0:
                state_key = (_grid_signature(), frozenset(used_indices))
                if state_key in visited_states:
                    return False
                visited_states.add(state_key)

            nodes_explored += 1

            if depth == 0:
                for idx, cand in enumerate(ordered_candidates):
                    for move in _anchor_moves(cand)[:12]:
                        written = apply_placement(grid, occupied_dirs, move)
                        placements.append(move)
                        used_indices.add(idx)
                        if _backtrack(used_indices):
                            return True
                        used_indices.remove(idx)
                        placements.pop()
                        revert_placement(grid, occupied_dirs, move, written)
                return False

            # Fast path for the final word: just find any valid intersecting placement.
            if depth == self._required_words - 1:
                for idx, cand in enumerate(ordered_candidates):
                    if idx in used_indices:
                        continue
                    moves = _intersecting_moves(cand)
                    if moves:
                        moves.sort(key=lambda m: (-m[0], m[1].row, m[1].col))
                        best_move = moves[0][1]
                        apply_placement(grid, occupied_dirs, best_move)
                        placements.append(best_move)
                        used_indices.add(idx)
                        max_depth = self._required_words
                        return True
                return False

            # Collect feasible moves per remaining candidate (MRV + forward checking).
            remaining_needed = self._required_words - depth
            candidate_options: list[tuple[int, list[tuple[int, PlacedWord]]]] = []
            for idx, cand in enumerate(ordered_candidates):
                if idx in used_indices:
                    continue
                moves = _intersecting_moves(cand)
                if moves:
                    candidate_options.append((idx, moves))

            # Forward-checking prune: not enough intersecting candidates remain.
            if len(candidate_options) < remaining_needed:
                return False

            across_count = sum(1 for p in placements if p.direction == Direction.ACROSS)
            down_count = len(placements) - across_count
            preferred_dir = Direction.DOWN if across_count > down_count else Direction.ACROSS

            # MRV: sort candidates by fewest valid placements, keeping candidate rank as tie-breaker.
            candidate_options.sort(key=lambda item: (len(item[1]), item[0]))

            flattened_moves: list[tuple[int, int, int, int, PlacedWord]] = []
            for cand_idx, moves in candidate_options:
                mrv_domain_size = len(moves)
                for hits, move in moves:
                    dir_penalty = 0 if move.direction == preferred_dir else 1
                    flattened_moves.append((mrv_domain_size, -hits, dir_penalty, cand_idx, move))

            # Sort deterministically: strong intersections & direction balance, MRV tie-break.
            flattened_moves.sort(
                key=lambda m: (
                    m[1],  # more intersections first
                    m[2],  # direction balance
                    m[0],  # MRV domain size
                    m[4].row,
                    m[4].col,
                    m[4].answer,
                )
            )

            for _, _, _, idx, move in flattened_moves[:20]:
                written = apply_placement(grid, occupied_dirs, move)
                placements.append(move)
                used_indices.add(idx)
                if _backtrack(used_indices):
                    return True
                used_indices.remove(idx)
                placements.pop()
                revert_placement(grid, occupied_dirs, move, written)

            return False

        if not _backtrack(set()):
            raise GridConstructionError(
                f"Failed to construct a {self._grid_size}x{self._grid_size} connected crossword "
                f"with {self._required_words} words from {len(fitting)} fitting candidates "
                f"(nodes_explored={nodes_explored}, max_depth={max_depth})."
            )

        return SolverResult(
            grid=clone_grid(grid),
            placements=list(placements),
            nodes_explored=nodes_explored,
        )
