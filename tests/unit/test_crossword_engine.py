"""Comprehensive unit tests for deterministic 9x9 crossword construction and validation."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from src.core.exceptions import GridConstructionError, PuzzleValidationError
from src.core.schemas import CandidateAnswer, CreatorStrategy, Direction, NewsCategory
from src.crossword.constraint_solver import ConstraintSolver
from src.crossword.grid_builder import CrosswordGridBuilder
from src.crossword.intersection_manager import BLACK_CELL, GRID_SIZE, REQUIRED_WORDS
from src.crossword.puzzle_validator import validate_puzzle


def _make_candidates(words: list[str]) -> list[CandidateAnswer]:
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    topics = list(NewsCategory)
    return [
        CandidateAnswer(
            answer=word,
            topic=topics[idx % len(topics)],
            article_id=f"art_{idx}",
            source_url=f"https://example.com/news/{idx}",
            published_at=now,
            evidence_passage=f"Evidence passage supporting {word.lower()} in daily news.",
            proposed_clue=f"Clue for item {idx + 1}",
            estimated_difficulty=0.5,
            confidence=0.9,
            familiarity_score=0.7,
        )
        for idx, word in enumerate(words)
    ]


def _solvable_words() -> list[str]:
    return [
        "ARSENAL",
        "ROBOTIC",
        "SILICON",
        "NETWORK",
        "ORBITAL",
        "CAPITAL",
        "THEATER",
        "CLIMATE",
        "ENERGY",
        "MARKET",
        "FINANCE",
        "SENATE",
    ]


def test_valid_crossword_construction_and_invariants() -> None:
    builder = CrosswordGridBuilder(ConstraintSolver(seed=42))
    puzzle = builder.build(
        candidates=_make_candidates(_solvable_words()),
        strategy=CreatorStrategy(),
        puzzle_date=date(2026, 12, 30),
        puzzle_id="puz_test_1",
    )

    assert len(puzzle.grid) == GRID_SIZE
    assert all(len(row) == GRID_SIZE for row in puzzle.grid)
    assert len(puzzle.entries) == REQUIRED_WORDS

    # Verify every entry matches grid characters
    for entry in puzzle.entries:
        dr = 0 if entry.direction == Direction.ACROSS else 1
        dc = 1 if entry.direction == Direction.ACROSS else 0
        for i, ch in enumerate(entry.answer):
            assert puzzle.grid[entry.row + i * dr][entry.col + i * dc] == ch

    # Verify top-to-bottom, left-to-right numbering
    numbers = [e.number for e in puzzle.entries]
    assert numbers == sorted(numbers)
    assert numbers[0] == 1

    # Verify PlayerPuzzleView isolation still holds
    player_view = puzzle.to_player_view()
    assert len(player_view.clues) == REQUIRED_WORDS
    for entry in puzzle.entries:
        assert entry.answer not in player_view.model_dump_json()


def test_deterministic_output_for_identical_inputs() -> None:
    cands = _make_candidates(_solvable_words())
    p1 = CrosswordGridBuilder(ConstraintSolver(seed=123)).build(
        cands, CreatorStrategy(), date(2026, 12, 30), "p1"
    )
    p2 = CrosswordGridBuilder(ConstraintSolver(seed=123)).build(
        cands, CreatorStrategy(), date(2026, 12, 30), "p2"
    )
    assert p1.grid == p2.grid
    assert [(e.clue_id, e.answer, e.row, e.col) for e in p1.entries] == [
        (e.clue_id, e.answer, e.row, e.col) for e in p2.entries
    ]


def test_backtracking_recovers_from_dead_end() -> None:
    # "ZULU" shares only Z/U/L; combined with a tightly coupled 8-word set,
    # if ZULU is tried or a greedy branch hits a dead end, backtracking must recover.
    words = [
        "ZZZZ",  # poor connector; should not prevent finding valid 8-word connected layout
        "ATONAL",
        "LATENT",
        "TALENT",
        "TENANT",
        "ENTERS",
        "STREAK",
        "SKATER",
        "RATERS",
    ]
    puzzle = CrosswordGridBuilder(ConstraintSolver(seed=7, max_nodes=25000)).build(
        candidates=_make_candidates(words),
        strategy=CreatorStrategy(),
        puzzle_date=date(2026, 12, 30),
        puzzle_id="puz_backtrack",
    )
    assert len(puzzle.entries) == 8
    validate_puzzle(puzzle)


def test_unsolvable_candidate_sets_raise_gracefully() -> None:
    # 1. Fewer than 8 fitting candidates (includes >9 char word rejected at grid stage)
    too_few = _make_candidates(["ARSENAL", "ROBOT", "SEMICONDUCTOR", "ALPHA"])
    with pytest.raises(GridConstructionError, match="Insufficient fitting candidates"):
        ConstraintSolver().solve(too_few)

    # 2. Disjoint alphabet sets (zero possible intersections)
    disjoint = _make_candidates(
        ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"]
    )
    with pytest.raises(GridConstructionError, match="Failed to construct"):
        ConstraintSolver(max_nodes=500).solve(disjoint)


def test_solver_deduplicates_duplicate_candidates() -> None:
    words = _solvable_words() + ["ARSENAL", "ROBOTIC"]
    puzzle = CrosswordGridBuilder(ConstraintSolver(seed=42)).build(
        _make_candidates(words), CreatorStrategy(), date(2026, 12, 30), "p_dedup"
    )
    answers = [e.answer for e in puzzle.entries]
    assert len(set(answers)) == 8


def test_validator_rejects_grid_dimension_and_entry_count_violations() -> None:
    puzzle = CrosswordGridBuilder(ConstraintSolver(seed=42)).build(
        _make_candidates(_solvable_words()), CreatorStrategy(), date(2026, 12, 30), "p_val"
    )

    bad_grid = puzzle.model_copy(update={"grid": puzzle.grid[:8]})
    with pytest.raises(PuzzleValidationError, match="9x9"):
        validate_puzzle(bad_grid)

    fewer_entries = puzzle.model_copy(update={"entries": puzzle.entries[:7]})
    with pytest.raises(PuzzleValidationError, match="exactly 8"):
        validate_puzzle(fewer_entries)


def test_validator_rejects_duplicate_answer_and_grid_mismatch() -> None:
    puzzle = CrosswordGridBuilder(ConstraintSolver(seed=42)).build(
        _make_candidates(_solvable_words()), CreatorStrategy(), date(2026, 12, 30), "p_val2"
    )

    # Duplicate answer
    dup_entries = [e.model_copy() for e in puzzle.entries]
    dup_entries[1] = dup_entries[1].model_copy(update={"answer": dup_entries[0].answer})
    with pytest.raises(PuzzleValidationError, match="Duplicate answer"):
        validate_puzzle(puzzle.model_copy(update={"entries": dup_entries}))

    # Grid mismatch (corrupt one letter on the grid)
    corrupt_grid = [row[:] for row in puzzle.grid]
    e0 = puzzle.entries[0]
    corrupt_grid[e0.row][e0.col] = "Z" if e0.answer[0] != "Z" else "X"
    with pytest.raises(PuzzleValidationError, match="Grid mismatch"):
        validate_puzzle(puzzle.model_copy(update={"grid": corrupt_grid}))


def test_validator_rejects_boundary_numbering_and_disconnected_errors() -> None:
    puzzle = CrosswordGridBuilder(ConstraintSolver(seed=42)).build(
        _make_candidates(_solvable_words()), CreatorStrategy(), date(2026, 12, 30), "p_val3"
    )

    # Invalid numbering
    bad_num_entries = [e.model_copy() for e in puzzle.entries]
    bad_num_entries[0] = bad_num_entries[0].model_copy(update={"number": 99, "clue_id": "99A"})
    with pytest.raises(PuzzleValidationError, match="Invalid numbering"):
        validate_puzzle(puzzle.model_copy(update={"entries": bad_num_entries}))

    # Boundary violation (entry shifted out of bounds)
    oob_entries = [e.model_copy() for e in puzzle.entries]
    oob_entries[0] = oob_entries[0].model_copy(update={"col": 8})
    with pytest.raises(PuzzleValidationError, match="out of bounds"):
        validate_puzzle(puzzle.model_copy(update={"entries": oob_entries}))

    # Disconnected crossword: construct a 9x9 grid with 2 separate components (4 + 4 words)
    disc_grid = [[BLACK_CELL for _ in range(9)] for _ in range(9)]
    # Component 1 (top-left): AAA across (0,0), AAB down (0,0), BBB across (2,0), BCC down (0,2)
    # Simpler: 2 isolated pairs of crossing words + 4 more, actually let's make 7 connected + 1 isolated
    isolated_entries = [e.model_copy() for e in puzzle.entries]
    # Place 8th entry in a completely empty row/col if possible, or build an explicit disconnected 8-word grid
    disc_words = [
        ("AAA", 0, 0, Direction.ACROSS),
        ("ABA", 0, 0, Direction.DOWN),
        ("BAA", 1, 0, Direction.ACROSS),
        ("ACA", 2, 0, Direction.ACROSS),
        ("DDD", 6, 6, Direction.ACROSS),
        ("DED", 6, 6, Direction.DOWN),
        ("EEE", 7, 6, Direction.ACROSS),
        ("DFF", 8, 6, Direction.ACROSS),
    ]
    for w, r, c, d in disc_words:
        dr = 0 if d == Direction.ACROSS else 1
        dc = 1 if d == Direction.ACROSS else 0
        for i, ch in enumerate(w):
            disc_grid[r + i * dr][c + i * dc] = ch

    starts = sorted({(r, c) for _, r, c, _ in disc_words})
    pos_to_num = {pos: n for n, pos in enumerate(starts, start=1)}
    for idx, (w, r, c, d) in enumerate(disc_words):
        num = pos_to_num[(r, c)]
        suf = "A" if d == Direction.ACROSS else "D"
        isolated_entries[idx] = isolated_entries[idx].model_copy(
            update={
                "answer": w,
                "row": r,
                "col": c,
                "direction": d,
                "number": num,
                "clue_id": f"{num}{suf}",
            }
        )
    with pytest.raises(PuzzleValidationError, match="disconnected"):
        validate_puzzle(puzzle.model_copy(update={"grid": disc_grid, "entries": isolated_entries}))
