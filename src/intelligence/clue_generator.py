"""Strategy-aligned clue generation and evidence re-verification."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.core.exceptions import EvidenceValidationError
from src.core.llm_client import LLMClient
from src.core.logging import get_logger
from src.core.schemas import CandidateAnswer, CreatorStrategy, NewsArticle
from src.intelligence.evidence_validator import validate_candidate_evidence

logger = get_logger("intelligence.clue_generator")


class RefinedClueResponse(BaseModel):
    """Structured response for a strategy-aligned crossword clue."""

    clue: str = Field(min_length=5)
    estimated_difficulty: float = Field(ge=0.0, le=1.0)


class ClueGenerator:
    """Refines candidate clues to match the current CreatorStrategy."""

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm = llm_client

    def refine_clue(
        self,
        candidate: CandidateAnswer,
        article: NewsArticle,
        strategy: CreatorStrategy,
    ) -> CandidateAnswer:
        """Generate a strategy-aligned clue and verify it remains grounded and leak-free."""
        system_prompt = (
            "You are a crossword clue writer. Write a single concise clue supported strictly "
            "by the provided evidence passage. Never include the answer word in the clue."
        )
        prompt = (
            f"Answer: {candidate.answer}\n"
            f"Evidence: {candidate.evidence_passage}\n"
            f"Current Clue: {candidate.proposed_clue}\n"
            f"Clue Specificity (0-1): {strategy.clue_specificity:.2f}\n"
            f"Clue Complexity (0-1): {strategy.clue_complexity:.2f}\n"
            f"Target Familiarity (0-1): {strategy.target_familiarity:.2f}"
        )

        refined = self._llm.generate_structured(
            prompt=prompt,
            response_model=RefinedClueResponse,
            system_prompt=system_prompt,
            temperature=0.2,
        )

        updated = candidate.model_copy(
            update={
                "proposed_clue": refined.clue.strip(),
                "estimated_difficulty": refined.estimated_difficulty,
            }
        )
        try:
            validate_candidate_evidence(updated, article)
            return updated
        except EvidenceValidationError as exc:
            logger.warning(
                "Refined clue for '%s' failed validation (%s); keeping original.",
                candidate.answer,
                exc,
            )
            return candidate
