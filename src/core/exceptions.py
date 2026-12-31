"""Domain-specific exception hierarchy for the AI News Crossword Engine."""

from __future__ import annotations


class CrosswordEngineError(Exception):
    """Base exception for all errors in the crossword engine."""


class ConfigurationError(CrosswordEngineError):
    """Raised when configuration, environment, or experiment dates are invalid."""


class NewsCollectionError(CrosswordEngineError):
    """Raised when fetching or parsing news feeds/articles fails."""


class NewsValidationError(CrosswordEngineError):
    """Raised when collected news fails date, evidence, or schema validation."""


class ExtractionError(CrosswordEngineError):
    """Raised when candidate answer or clue extraction fails."""


class EvidenceValidationError(CrosswordEngineError):
    """Raised when a candidate answer or clue lacks valid article evidence."""


class GridConstructionError(CrosswordEngineError):
    """Raised when deterministic 9x9 crossword construction fails."""


class PuzzleValidationError(CrosswordEngineError):
    """Raised when a constructed puzzle violates crossword invariants."""


class InformationAccessViolationError(CrosswordEngineError):
    """Raised when player-access isolation rules are violated."""


class LLMClientError(CrosswordEngineError):
    """Raised when an LLM request fails or returns invalid structured output."""
