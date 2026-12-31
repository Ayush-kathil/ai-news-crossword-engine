"""Unit tests for intelligence extraction, evidence validation, and candidate selection."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from src.core.exceptions import EvidenceValidationError
from src.core.llm_client import DeterministicMockLLMClient
from src.core.schemas import CandidateAnswer, CreatorStrategy, NewsArticle, NewsCategory
from src.intelligence.answer_selector import select_candidates
from src.intelligence.clue_generator import ClueGenerator, RefinedClueResponse
from src.intelligence.entity_extractor import (
    EntityExtractor,
    ExtractedCandidateBatch,
    _ExtractedCandidateItem,
)
from src.intelligence.evidence_validator import validate_candidate_evidence


def _sample_article() -> NewsArticle:
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    return NewsArticle(
        article_id="art_tech_1",
        title="Semiconductor plant opens in Dresden",
        url="https://example.com/tech/dresden",
        published_at=now,
        puzzle_date=date(2026, 12, 30),
        category=NewsCategory.TECHNOLOGY,
        publisher="TechDaily",
        text=(
            "A major semiconductor manufacturing plant opened in Dresden on Wednesday, "
            "boosting European microchip production and creating thousands of engineering jobs."
        ),
        retrieved_at=now,
    )


def test_candidate_answer_allows_long_words_without_arbitrary_9_char_cap() -> None:
    article = _sample_article()
    cand = CandidateAnswer(
        answer="SEMICONDUCTOR",  # 13 chars — must be allowed at extraction time
        topic=NewsCategory.TECHNOLOGY,
        article_id=article.article_id,
        source_url=article.url,
        published_at=article.published_at,
        evidence_passage="A major semiconductor manufacturing plant opened in Dresden",
        proposed_clue="Chip industry component built at a new Dresden plant",
        estimated_difficulty=0.5,
        confidence=0.9,
        familiarity_score=0.7,
    )
    assert len(cand.answer) == 13
    validate_candidate_evidence(cand, article)


def test_evidence_validator_rejects_fabricated_evidence_and_clue_leak() -> None:
    article = _sample_article()
    fabricated = CandidateAnswer(
        answer="DRESDEN",
        topic=NewsCategory.TECHNOLOGY,
        article_id=article.article_id,
        source_url=article.url,
        published_at=article.published_at,
        evidence_passage="This sentence was completely invented and never appeared in the story.",
        proposed_clue="German city hosting the new plant",
        estimated_difficulty=0.4,
        confidence=0.9,
    )
    with pytest.raises(EvidenceValidationError):
        validate_candidate_evidence(fabricated, article)

    leaked = fabricated.model_copy(
        update={
            "evidence_passage": "plant opened in Dresden on Wednesday",
            "proposed_clue": "City of Dresden where the plant opened",
        }
    )
    with pytest.raises(EvidenceValidationError):
        validate_candidate_evidence(leaked, article)


def test_entity_extractor_and_clue_generator_with_mock_llm() -> None:
    article = _sample_article()
    mock_llm = DeterministicMockLLMClient()
    mock_llm.register_handler(
        ExtractedCandidateBatch,
        lambda _p, _s: ExtractedCandidateBatch(
            candidates=[
                _ExtractedCandidateItem(
                    answer="DRESDEN",
                    evidence_passage="A major semiconductor manufacturing plant opened in Dresden",
                    proposed_clue="German city with a new chip plant",
                    estimated_difficulty=0.45,
                    confidence=0.9,
                    familiarity_score=0.75,
                ),
                _ExtractedCandidateItem(
                    answer="INVENTED",
                    evidence_passage="Not in the article at all anywhere",
                    proposed_clue="Should be rejected",
                    estimated_difficulty=0.5,
                    confidence=0.9,
                ),
            ]
        ),
    )
    mock_llm.register_handler(
        RefinedClueResponse,
        lambda _p, _s: RefinedClueResponse(
            clue="Saxon city that welcomed a new microchip factory",
            estimated_difficulty=0.5,
        ),
    )

    strategy = CreatorStrategy()
    extractor = EntityExtractor(mock_llm)
    candidates = extractor.extract_from_article(article, strategy)
    assert len(candidates) == 1
    assert candidates[0].answer == "DRESDEN"

    generator = ClueGenerator(mock_llm)
    refined = generator.refine_clue(candidates[0], article, strategy)
    assert refined.proposed_clue == "Saxon city that welcomed a new microchip factory"


def test_select_candidates_deduplicates_and_diversifies_topics() -> None:
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    c1 = CandidateAnswer(
        answer="DRESDEN",
        topic=NewsCategory.TECHNOLOGY,
        article_id="a1",
        source_url="https://example.com/1",
        published_at=now,
        evidence_passage="plant opened in Dresden",
        proposed_clue="German city",
        estimated_difficulty=0.5,
        confidence=0.9,
    )
    c2 = c1.model_copy(update={"answer": "ARSENAL", "topic": NewsCategory.SPORTS})
    c3 = c1.model_copy(update={"confidence": 0.2})  # below min_confidence

    selected = select_candidates([c1, c2, c3], CreatorStrategy(min_confidence=0.6))
    answers = [c.answer for c in selected]
    assert answers == ["ARSENAL", "DRESDEN"]
