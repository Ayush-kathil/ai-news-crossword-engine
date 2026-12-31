"""Structured LLM-assisted candidate answer extraction from verified articles."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.core.exceptions import ExtractionError
from src.core.llm_client import LLMClient
from src.core.logging import get_logger
from src.core.schemas import CandidateAnswer, CreatorStrategy, NewsArticle
from src.intelligence.evidence_validator import validate_candidate_evidence

logger = get_logger("intelligence.entity_extractor")


class _ExtractedCandidateItem(BaseModel):
    answer: str = Field(min_length=3)
    evidence_passage: str = Field(min_length=10)
    proposed_clue: str = Field(min_length=5)
    estimated_difficulty: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    familiarity_score: float = Field(default=0.5, ge=0.0, le=1.0)


class ExtractedCandidateBatch(BaseModel):
    """Structured response model for LLM candidate extraction."""

    candidates: list[_ExtractedCandidateItem] = Field(default_factory=list)


class EntityExtractor:
    """Extracts grounded crossword candidates from news articles."""

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm = llm_client

    def extract_from_article(
        self,
        article: NewsArticle,
        strategy: CreatorStrategy,
        max_candidates: int = 6,
    ) -> list[CandidateAnswer]:
        """Extract and validate candidate answers from a single *article*."""
        system_prompt = (
            "You are a crossword editor extracting single-word uppercase A-Z answers "
            "and concise clues strictly from the provided news article. "
            "Never invent facts outside the article. "
            "Every evidence_passage must be a verbatim quote from the article. "
            "Never include the answer word inside proposed_clue."
        )
        prompt = (
            f"Article ID: {article.article_id}\n"
            f"Category: {article.category.value}\n"
            f"Title: {article.title}\n"
            f"Text: {article.text}\n\n"
            f"Creator Strategy:\n"
            f"- Target familiarity (0=obscure, 1=widely known): {strategy.target_familiarity:.2f}\n"
            f"- Clue specificity (0=broad, 1=specific): {strategy.clue_specificity:.2f}\n"
            f"- Clue complexity (0=simple, 1=tricky): {strategy.clue_complexity:.2f}\n\n"
            f"Extract up to {max_candidates} single-word uppercase A-Z answers (length >= 3)."
        )

        batch = self._llm.generate_structured(
            prompt=prompt,
            response_model=ExtractedCandidateBatch,
            system_prompt=system_prompt,
            temperature=0.2,
        )

        valid: list[CandidateAnswer] = []
        for item in batch.candidates:
            try:
                candidate = CandidateAnswer(
                    answer=item.answer,
                    topic=article.category,
                    article_id=article.article_id,
                    source_url=article.url,
                    published_at=article.published_at,
                    evidence_passage=item.evidence_passage,
                    proposed_clue=item.proposed_clue,
                    estimated_difficulty=item.estimated_difficulty,
                    confidence=item.confidence,
                    familiarity_score=item.familiarity_score,
                )
                validate_candidate_evidence(candidate, article)
                valid.append(candidate)
            except Exception as exc:
                logger.debug("Discarded candidate '%s': %s", item.answer, exc)

        return valid

    def extract_from_articles(
        self,
        articles: list[NewsArticle],
        strategy: CreatorStrategy,
        max_per_article: int = 6,
    ) -> list[CandidateAnswer]:
        """Extract validated candidates across a list of articles."""
        all_candidates: list[CandidateAnswer] = []
        for article in articles:
            all_candidates.extend(
                self.extract_from_article(article, strategy, max_candidates=max_per_article)
            )
        if not all_candidates:
            raise ExtractionError("No valid grounded candidates could be extracted from articles.")
        return all_candidates
