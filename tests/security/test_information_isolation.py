"""Security tests verifying strict player information isolation and oracle prevention."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from src.agents.base_player import PlayerGuessResponse
from src.agents.information_access import AnswerVerifier, InformationAccessFilter
from src.agents.sports_player import SportsFanPlayer
from src.core.exceptions import InformationAccessViolationError
from src.core.llm_client import DeterministicMockLLMClient
from src.core.schemas import (
    CandidateAnswer,
    CreatorStrategy,
    NewsArticle,
    NewsCategory,
    PersonaType,
    PlayerNewsContext,
)
from src.crossword.constraint_solver import ConstraintSolver
from src.crossword.grid_builder import CrosswordGridBuilder


def test_player_prompts_never_receive_answers_evidence_or_strategy() -> None:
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
            source_url=f"https://secret-source.example.com/{i}",
            published_at=now,
            evidence_passage=f"CREATOR_ONLY_EVIDENCE_{w}",
            proposed_clue=f"Clue {i + 1}",
            estimated_difficulty=0.42,
            confidence=0.91,
        )
        for i, w in enumerate(words)
    ]
    strategy = CreatorStrategy(target_familiarity=0.777, clue_specificity=0.888)
    puzzle = CrosswordGridBuilder(ConstraintSolver(seed=42)).build(
        cands, strategy, date(2026, 12, 30), "puz_sec"
    )

    articles = [
        NewsArticle(
            article_id="art_sp",
            title="Sports headline",
            url="https://example.com/sp",
            published_at=now,
            puzzle_date=date(2026, 12, 30),
            category=NewsCategory.SPORTS,
            publisher="Pub",
            text="Permitted sports article body text exceeding eighty characters for testing purposes.",
            retrieved_at=now,
        ),
        NewsArticle(
            article_id="art_po",
            title="Politics headline only",
            url="https://example.com/po",
            published_at=now,
            puzzle_date=date(2026, 12, 30),
            category=NewsCategory.POLITICS,
            publisher="Pub",
            text="SECRET_POLITICS_FULL_TEXT_MUST_NOT_LEAK_TO_SPORTS_FAN " * 2,
            retrieved_at=now,
        ),
    ]

    llm = DeterministicMockLLMClient(
        {PlayerGuessResponse: lambda _p, _s: PlayerGuessResponse(guess="GUESS")}
    )
    ctx = InformationAccessFilter.build_context(PersonaType.SPORTS_FAN, articles)
    SportsFanPlayer(llm).play(puzzle.to_player_view(), ctx, AnswerVerifier(puzzle))

    assert len(llm.calls) == 3
    for call in llm.calls:
        combined = f"{call['system_prompt']}\n{call['prompt']}"
        for entry in puzzle.entries:
            assert entry.answer not in combined
            assert entry.evidence_passage not in combined
            assert entry.source_url not in combined
        assert "0.777" not in combined
        assert "0.888" not in combined
        assert "SECRET_POLITICS_FULL_TEXT_MUST_NOT_LEAK_TO_SPORTS_FAN" not in combined
        assert "Politics headline only" in combined


def test_answer_verifier_blocks_repeated_oracle_probing() -> None:
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    words = [
        "ARSENAL", "ROBOTIC", "SILICON", "NETWORK",
        "ORBITAL", "CAPITAL", "THEATER", "CLIMATE",
        "ENERGY", "MARKET", "FINANCE", "SENATE",
    ]
    cands = [
        CandidateAnswer(
            answer=w,
            topic=NewsCategory.TECHNOLOGY,
            article_id=f"a{i}",
            source_url=f"https://example.com/{i}",
            published_at=now,
            evidence_passage=f"Evidence for {w} in article.",
            proposed_clue=f"Clue {i}",
            estimated_difficulty=0.5,
            confidence=0.9,
        )
        for i, w in enumerate(words)
    ]
    puzzle = CrosswordGridBuilder(ConstraintSolver(seed=42)).build(
        cands, CreatorStrategy(), date(2026, 12, 30), "puz_oracle"
    )
    verifier = AnswerVerifier(puzzle)
    first_clue_id = puzzle.entries[0].clue_id
    assert verifier.verify_once(first_clue_id, "WRONG") is False
    with pytest.raises(InformationAccessViolationError, match="repeated probing is forbidden"):
        verifier.verify_once(first_clue_id, puzzle.entries[0].answer)


def test_invalid_persona_context_is_rejected() -> None:
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    bad_ctx = PlayerNewsContext(
        persona=PersonaType.SPORTS_FAN,
        allowed_categories=[NewsCategory.SPORTS],
        full_articles=[
            NewsArticle(
                article_id="art_bad",
                title="Politics",
                url="https://example.com/po",
                published_at=now,
                puzzle_date=date(2026, 12, 30),
                category=NewsCategory.POLITICS,
                publisher="Pub",
                text="Disallowed full article text for sports fan persona.",
                retrieved_at=now,
            )
        ],
        headlines_only=[],
    )
    with pytest.raises(InformationAccessViolationError, match="cannot access full article"):
        InformationAccessFilter.assert_valid_context(bad_ctx)
