"""Unit and isolation tests for performance tracking, difficulty analysis, and adaptive learning."""

from __future__ import annotations

import inspect
import json
from datetime import date, datetime, timezone
from pathlib import Path

from src.core.schemas import (
    CandidateAnswer,
    ClueAttemptRecord,
    CreatorStrategy,
    Direction,
    NewsCategory,
    PersonaPlayResult,
    PersonaType,
    PlayerClueItem,
    PlayerPuzzleView,
)
from src.evaluation.analytics import compute_experiment_summary
from src.evaluation.difficulty_analyzer import DifficultyAnalyzer
from src.evaluation.performance_tracker import PerformanceTracker
from src.intelligence.answer_selector import select_candidates
from src.learning.adaptive_optimizer import AdaptiveOptimizer
from src.learning.learning_history import LearningHistory
from src.learning.strategy import STRATEGY_BOUNDS


def _player_view() -> PlayerPuzzleView:
    topics = [
        NewsCategory.SPORTS,
        NewsCategory.ENTERTAINMENT,
        NewsCategory.POLITICS,
        NewsCategory.BUSINESS,
        NewsCategory.TECHNOLOGY,
        NewsCategory.SPORTS,
        NewsCategory.ENTERTAINMENT,
        NewsCategory.OTHER,
    ]
    clues = [
        PlayerClueItem(
            clue_id=f"{i + 1}A",
            number=i + 1,
            direction=Direction.ACROSS,
            row=i,
            col=0,
            length=6,
            clue=f"Clue {i + 1}",
            topic=topics[i],
        )
        for i in range(8)
    ]
    return PlayerPuzzleView(
        puzzle_id="puz_eval",
        puzzle_date=date(2026, 12, 30),
        grid_size=9,
        clues=clues,
    )


def _make_persona_result(
    persona: PersonaType,
    correct_indices: set[int],
    threshold: int,
) -> PersonaPlayResult:
    attempts: list[ClueAttemptRecord] = []
    consec = 0
    max_consec = 0
    solved = 0
    gave_up = False
    for i in range(8):
        ok = i in correct_indices
        if ok:
            solved += 1
            consec = 0
        else:
            consec += 1
            max_consec = max(max_consec, consec)
        attempts.append(
            ClueAttemptRecord(
                clue_id=f"{i + 1}A",
                guess="GUESS",
                is_correct=ok,
                consecutive_misses_after=consec,
                permitted_article_count=2,
                permitted_headline_count=4,
            )
        )
        if consec >= threshold:
            gave_up = True
            break

    return PersonaPlayResult(
        persona=persona,
        puzzle_id="puz_eval",
        solved_count=solved,
        total_clues=8,
        attempts=attempts,
        gave_up=gave_up,
        give_up_threshold=threshold,
        max_consecutive_misses=max_consec,
    )


def test_performance_tracker_and_difficulty_analyzer() -> None:
    view = _player_view()
    results = [
        _make_persona_result(PersonaType.SPORTS_FAN, {0, 1}, 3),  # solves 2, gives up
        _make_persona_result(PersonaType.ENTERTAINMENT_FAN, {0, 1, 2}, 4),  # solves 3, gives up
        _make_persona_result(PersonaType.CURRENT_AFFAIRS_FAN, {0, 2, 3, 4}, 6),  # solves 4
    ]

    tracker = PerformanceTracker()
    report = tracker.evaluate_round(1, date(2026, 12, 30), "puz_eval", results, view)

    assert report.persona_metrics[PersonaType.SPORTS_FAN].solved_count == 2
    assert report.persona_metrics[PersonaType.ENTERTAINMENT_FAN].solved_count == 3
    assert report.persona_metrics[PersonaType.CURRENT_AFFAIRS_FAN].solved_count == 4
    assert report.average_solved == 3.0
    assert report.observed_difficulty == "too_hard"
    assert report.within_target_band is False

    diff = DifficultyAnalyzer().analyze(report)
    assert diff.insufficient_evidence is False
    assert "1A" in diff.immediately_solved_clues  # all 3 solved 1A
    assert diff.persona_disparity == 2
    assert len(diff.give_up_personas) == 2


def test_optimizer_updates_on_too_hard_too_easy_and_in_target() -> None:
    view = _player_view()
    tracker = PerformanceTracker()
    analyzer = DifficultyAnalyzer()
    optimizer = AdaptiveOptimizer()
    strategy = CreatorStrategy()

    # 1. Too hard (avg=2.67) -> familiarity & specificity up, complexity down
    hard_results = [
        _make_persona_result(PersonaType.SPORTS_FAN, {0, 1}, 3),
        _make_persona_result(PersonaType.ENTERTAINMENT_FAN, {0, 1, 2}, 4),
        _make_persona_result(PersonaType.CURRENT_AFFAIRS_FAN, {0, 1, 2}, 6),
    ]
    hard_perf = tracker.evaluate_round(1, date(2026, 12, 25), "p1", hard_results, view)
    hard_diff = analyzer.analyze(hard_perf)
    dec_hard = optimizer.optimize(strategy, hard_perf, hard_diff)
    assert dec_hard.strategy_after.target_familiarity > strategy.target_familiarity
    assert dec_hard.strategy_after.clue_specificity > strategy.clue_specificity
    assert dec_hard.strategy_after.clue_complexity < strategy.clue_complexity

    # Reproducibility check
    dec_hard_2 = optimizer.optimize(strategy, hard_perf, hard_diff)
    assert dec_hard == dec_hard_2

    # 2. Too easy (avg=7.33) -> familiarity & specificity down, complexity up
    easy_results = [
        _make_persona_result(PersonaType.SPORTS_FAN, {0, 1, 2, 3, 4, 5, 6}, 3),
        _make_persona_result(PersonaType.ENTERTAINMENT_FAN, {0, 1, 2, 3, 4, 5, 6}, 4),
        _make_persona_result(PersonaType.CURRENT_AFFAIRS_FAN, {0, 1, 2, 3, 4, 5, 6, 7}, 6),
    ]
    easy_perf = tracker.evaluate_round(2, date(2026, 12, 26), "p2", easy_results, view)
    easy_diff = analyzer.analyze(easy_perf)
    dec_easy = optimizer.optimize(strategy, easy_perf, easy_diff)
    assert dec_easy.strategy_after.target_familiarity < strategy.target_familiarity
    assert dec_easy.strategy_after.clue_complexity > strategy.clue_complexity

    # 3. Within target [5, 6] with low disparity -> stable
    target_results = [
        _make_persona_result(PersonaType.SPORTS_FAN, {0, 1, 2, 3, 4}, 3),
        _make_persona_result(PersonaType.ENTERTAINMENT_FAN, {0, 1, 2, 3, 4, 5}, 4),
        _make_persona_result(PersonaType.CURRENT_AFFAIRS_FAN, {0, 1, 2, 3, 4, 5}, 6),
    ]
    target_perf = tracker.evaluate_round(3, date(2026, 12, 27), "p3", target_results, view)
    target_diff = analyzer.analyze(target_perf)
    dec_target = optimizer.optimize(strategy, target_perf, target_diff)
    assert dec_target.parameter_deltas == {}


def test_optimizer_respects_bounds_and_insufficient_evidence() -> None:
    view = _player_view()
    tracker = PerformanceTracker()
    analyzer = DifficultyAnalyzer()
    optimizer = AdaptiveOptimizer()

    # Insufficient evidence: only 1 persona with 3 attempts
    sparse_results = [_make_persona_result(PersonaType.SPORTS_FAN, set(), 3)]
    sparse_perf = tracker.evaluate_round(1, date(2026, 12, 25), "p_sparse", sparse_results, view)
    sparse_diff = analyzer.analyze(sparse_perf)
    assert sparse_diff.insufficient_evidence is True
    dec = optimizer.optimize(CreatorStrategy(), sparse_perf, sparse_diff)
    assert dec.parameter_deltas == {}
    assert "insufficient" in dec.reason_for_change.lower()

    # Repeated updates stay clamped within STRATEGY_BOUNDS
    strat = CreatorStrategy(target_familiarity=0.93, clue_specificity=0.93, clue_complexity=0.12)
    hard_results = [
        _make_persona_result(PersonaType.SPORTS_FAN, set(), 3),
        _make_persona_result(PersonaType.ENTERTAINMENT_FAN, set(), 4),
        _make_persona_result(PersonaType.CURRENT_AFFAIRS_FAN, set(), 6),
    ]
    hard_perf = tracker.evaluate_round(1, date(2026, 12, 25), "p_hard", hard_results, view)
    hard_diff = analyzer.analyze(hard_perf)
    for _ in range(5):
        strat = optimizer.optimize(strat, hard_perf, hard_diff).strategy_after
    for field_name, (low, high) in STRATEGY_BOUNDS.items():
        val = getattr(strat, field_name)
        assert low <= val <= high


def test_strategy_changes_affect_subsequent_candidate_selection() -> None:
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    obscure = CandidateAnswer(
        answer="OBSCURE",
        topic=NewsCategory.TECHNOLOGY,
        article_id="a1",
        source_url="https://example.com/1",
        published_at=now,
        evidence_passage="Obscure technical term in article.",
        proposed_clue="Technical term",
        estimated_difficulty=0.8,
        confidence=0.9,
        familiarity_score=0.2,
    )
    familiar = obscure.model_copy(
        update={"answer": "FAMILIAR", "familiarity_score": 0.9, "estimated_difficulty": 0.2}
    )

    low_fam = select_candidates([obscure, familiar], CreatorStrategy(target_familiarity=0.2))
    high_fam = select_candidates([obscure, familiar], CreatorStrategy(target_familiarity=0.9))
    assert low_fam[0].answer == "OBSCURE"
    assert high_fam[0].answer == "FAMILIAR"


def test_learning_history_and_honest_analytics_on_improvement_and_decline(tmp_path: Path) -> None:
    view = _player_view()
    tracker = PerformanceTracker()
    analyzer = DifficultyAnalyzer()
    optimizer = AdaptiveOptimizer()
    history = LearningHistory()

    # Honest decline scenario: Round 1 avg=5.0 -> Round 2 avg=2.33
    r1 = tracker.evaluate_round(
        1,
        date(2026, 12, 25),
        "p1",
        [
            _make_persona_result(PersonaType.SPORTS_FAN, {0, 1, 2, 3, 4}, 3),
            _make_persona_result(PersonaType.ENTERTAINMENT_FAN, {0, 1, 2, 3, 4}, 4),
            _make_persona_result(PersonaType.CURRENT_AFFAIRS_FAN, {0, 1, 2, 3, 4}, 6),
        ],
        view,
    )
    r2 = tracker.evaluate_round(
        2,
        date(2026, 12, 26),
        "p2",
        [
            _make_persona_result(PersonaType.SPORTS_FAN, {0, 1}, 3),
            _make_persona_result(PersonaType.ENTERTAINMENT_FAN, {0, 1}, 4),
            _make_persona_result(PersonaType.CURRENT_AFFAIRS_FAN, {0, 1, 2}, 6),
        ],
        view,
    )

    strat = CreatorStrategy()
    for r in (r1, r2):
        d = analyzer.analyze(r)
        dec = optimizer.optimize(strat, r, d)
        history.record_round(r, d, dec)
        strat = dec.strategy_after

    log_path = history.save(tmp_path / "improvement_log.json")
    loaded = json.loads(log_path.read_text(encoding="utf-8"))
    assert len(loaded) == 2
    assert loaded[0]["round_number"] == 1
    assert loaded[1]["round_number"] == 2

    summary = compute_experiment_summary([r1, r2], history.entries)
    assert summary.performance_declined is True
    assert summary.measurable_improvement is False
    assert "declined" in summary.honest_assessment.lower()


def test_optimizer_has_no_answer_key_access() -> None:
    sig = inspect.signature(AdaptiveOptimizer.optimize)
    param_names = set(sig.parameters.keys())
    assert "puzzle" not in param_names
    assert "answers" not in param_names
    assert "creator_record" not in param_names
