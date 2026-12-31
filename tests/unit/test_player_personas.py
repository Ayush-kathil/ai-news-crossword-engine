"""Unit tests for fixed player personas, miss tracking, and give-up thresholds."""

from __future__ import annotations

from datetime import date, datetime, timezone

from src.agents.current_affairs_player import CurrentAffairsFanPlayer
from src.agents.entertainment_player import EntertainmentFanPlayer
from src.agents.information_access import AnswerVerifier, InformationAccessFilter
from src.agents.base_player import PlayerGuessResponse
from src.agents.sports_player import SportsFanPlayer
from src.core.llm_client import DeterministicMockLLMClient
from src.core.schemas import (
    CandidateAnswer,
    CreatorStrategy,
    NewsArticle,
    NewsCategory,
    PersonaType,
)
from src.crossword.constraint_solver import ConstraintSolver
from src.crossword.grid_builder import CrosswordGridBuilder


def _sample_articles() -> list[NewsArticle]:
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    d = date(2026, 12, 30)
    specs = [
        ("art_sp", NewsCategory.SPORTS, "ARSENAL", "Arsenal win in London"),
        ("art_en", NewsCategory.ENTERTAINMENT, "THEATER", "Broadway theater hits record"),
        ("art_po", NewsCategory.POLITICS, "SENATE", "Senate passes budget bill"),
        ("art_bu", NewsCategory.BUSINESS, "MARKET", "Global market rallies today"),
        ("art_te", NewsCategory.TECHNOLOGY, "ROBOTIC", "Robotic arm debuts in Zurich"),
        ("art_ot", NewsCategory.OTHER, "CLIMATE", "Climate summit opens in Geneva"),
    ]
    return [
        NewsArticle(
            article_id=aid,
            title=title,
            url=f"https://example.com/{aid}",
            published_at=now,
            puzzle_date=d,
            category=cat,
            publisher="TestPub",
            text=f"FULL_BODY_MARKER_{aid}: {title} with detailed reporting exceeding eighty characters for validation.",
            retrieved_at=now,
        )
        for aid, cat, _, title in specs
    ]


def _sample_puzzle():
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    words = [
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
    cands = [
        CandidateAnswer(
            answer=w,
            topic=NewsCategory.SPORTS if i == 0 else NewsCategory.TECHNOLOGY,
            article_id=f"art_{i}",
            source_url=f"https://example.com/{i}",
            published_at=now,
            evidence_passage=f"CREATOR_EVIDENCE_SECRET_{w} from article {i}.",
            proposed_clue=f"Clue {i + 1} for puzzle",
            estimated_difficulty=0.5,
            confidence=0.9,
        )
        for i, w in enumerate(words)
    ]
    return CrosswordGridBuilder(ConstraintSolver(seed=42)).build(
        cands, CreatorStrategy(target_familiarity=0.73), date(2026, 12, 30), "puz_p4"
    )


def test_information_access_filter_enforces_persona_categories() -> None:
    articles = _sample_articles()

    sp_ctx = InformationAccessFilter.build_context(PersonaType.SPORTS_FAN, articles)
    assert [a.category for a in sp_ctx.full_articles] == [NewsCategory.SPORTS]
    assert len(sp_ctx.headlines_only) == 5

    en_ctx = InformationAccessFilter.build_context(PersonaType.ENTERTAINMENT_FAN, articles)
    assert [a.category for a in en_ctx.full_articles] == [NewsCategory.ENTERTAINMENT]
    assert len(en_ctx.headlines_only) == 5

    ca_ctx = InformationAccessFilter.build_context(PersonaType.CURRENT_AFFAIRS_FAN, articles)
    assert {a.category for a in ca_ctx.full_articles} == {
        NewsCategory.POLITICS,
        NewsCategory.BUSINESS,
        NewsCategory.TECHNOLOGY,
    }
    assert len(ca_ctx.headlines_only) == 3


def test_give_up_thresholds_for_all_three_personas() -> None:
    puzzle = _sample_puzzle()
    player_view = puzzle.to_player_view()
    articles = _sample_articles()

    always_wrong_llm = DeterministicMockLLMClient(
        {PlayerGuessResponse: lambda _p, _s: PlayerGuessResponse(guess="WRONG")}
    )

    for player_cls, expected_limit in [
        (SportsFanPlayer, 3),
        (EntertainmentFanPlayer, 4),
        (CurrentAffairsFanPlayer, 6),
    ]:
        player = player_cls(always_wrong_llm)
        ctx = InformationAccessFilter.build_context(player.persona_type, articles)
        res = player.play(player_view, ctx, AnswerVerifier(puzzle))
        assert res.solved_count == 0
        assert res.gave_up is True
        assert res.give_up_threshold == expected_limit
        assert len(res.attempts) == expected_limit
        assert res.max_consecutive_misses == expected_limit


def test_miss_counter_resets_after_correct_guess_and_no_memory_between_puzzles() -> None:
    puzzle = _sample_puzzle()
    player_view = puzzle.to_player_view()
    articles = _sample_articles()

    # Sequence for SportsFan (limit 3): miss, miss, HIT (resets to 0), miss, miss, miss -> gives up at 6th clue
    answers = [e.answer for e in puzzle.entries]
    sequence = ["BAD", "BAD", answers[2], "BAD", "BAD", "BAD", answers[6], answers[7]]
    call_idx = {"i": 0}

    def _seq_handler(_p: str, _s: str) -> PlayerGuessResponse:
        idx = call_idx["i"]
        call_idx["i"] += 1
        return PlayerGuessResponse(guess=sequence[idx])

    llm = DeterministicMockLLMClient({PlayerGuessResponse: _seq_handler})
    player = SportsFanPlayer(llm)
    ctx = InformationAccessFilter.build_context(PersonaType.SPORTS_FAN, articles)
    res = player.play(player_view, ctx, AnswerVerifier(puzzle))

    assert res.solved_count == 1
    assert res.gave_up is True
    assert len(res.attempts) == 6
    assert res.attempts[2].is_correct is True
    assert res.attempts[2].consecutive_misses_after == 0
    assert res.attempts[5].consecutive_misses_after == 3

    # Play a second puzzle with all-correct responses: proves no persistent memory/miss carryover
    all_correct_idx = {"i": 0}
    correct_llm = DeterministicMockLLMClient(
        {
            PlayerGuessResponse: lambda _p, _s: PlayerGuessResponse(
                guess=answers[all_correct_idx.__setitem__("i", all_correct_idx["i"] + 1) or all_correct_idx["i"] - 1]
            )
        }
    )
    player2 = SportsFanPlayer(correct_llm)
    res2 = player2.play(player_view, ctx, AnswerVerifier(puzzle))
    assert res2.solved_count == 8
    assert res2.gave_up is False
    assert res2.max_consecutive_misses == 0


def test_player_handles_empty_news_context_gracefully() -> None:
    puzzle = _sample_puzzle()
    player_view = puzzle.to_player_view()
    empty_ctx = InformationAccessFilter.build_context(PersonaType.SPORTS_FAN, [])
    llm = DeterministicMockLLMClient(
        {PlayerGuessResponse: lambda _p, _s: PlayerGuessResponse(guess="UNKNOWN")}
    )
    res = SportsFanPlayer(llm).play(player_view, empty_ctx, AnswerVerifier(puzzle))
    assert res.gave_up is True
    assert res.attempts[0].permitted_article_count == 0
    assert res.attempts[0].permitted_headline_count == 0
