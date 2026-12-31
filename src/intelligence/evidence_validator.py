"""Deterministic evidence and clue grounding validation."""

from __future__ import annotations

import re

from src.core.exceptions import EvidenceValidationError
from src.core.schemas import CandidateAnswer, NewsArticle

_WS_RE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def validate_candidate_evidence(candidate: CandidateAnswer, article: NewsArticle) -> None:
    """Verify that *candidate* is genuinely grounded in *article* without answer leakage."""
    if candidate.article_id != article.article_id:
        raise EvidenceValidationError(
            f"Candidate article_id '{candidate.article_id}' does not match '{article.article_id}'."
        )

    norm_article = _normalize(f"{article.title} {article.text}")
    norm_evidence = _normalize(candidate.evidence_passage)

    if len(norm_evidence) < 10:
        raise EvidenceValidationError("Evidence passage is too short.")

    # Require the evidence passage to appear in the article text/title.
    if norm_evidence not in norm_article:
        # Fallback: require at least 80% of significant evidence tokens to appear in the article.
        ev_tokens = {t for t in re.findall(r"[a-z0-9]{3,}", norm_evidence)}
        art_tokens = set(re.findall(r"[a-z0-9]{3,}", norm_article))
        overlap = len(ev_tokens & art_tokens) / max(len(ev_tokens), 1)
        if overlap < 0.8:
            raise EvidenceValidationError(
                f"Evidence passage for '{candidate.answer}' is not supported by article '{article.article_id}'."
            )

    # Verify the answer itself is grounded in the article.
    answer_lower = candidate.answer.lower()
    article_alpha = re.sub(r"[^a-z]", "", norm_article)
    if answer_lower not in norm_article and answer_lower not in article_alpha:
        raise EvidenceValidationError(
            f"Answer '{candidate.answer}' is not present in article '{article.article_id}'."
        )

    # Verify the clue does not directly contain the answer word.
    clue_tokens = set(re.findall(r"[a-z]+", candidate.proposed_clue.lower()))
    if answer_lower in clue_tokens:
        raise EvidenceValidationError(
            f"Proposed clue for '{candidate.answer}' leaks the answer."
        )
