"""Foundational Pydantic schemas with strict Creator vs. Player DTO separation."""

from __future__ import annotations

import re
from datetime import date, datetime
from enum import Enum

from pydantic import BaseModel, Field, field_validator

_UPPERCASE_ALPHA_RE = re.compile(r"^[A-Z]+$")


class NewsCategory(str, Enum):
    """Supported news categories."""

    SPORTS = "sports"
    ENTERTAINMENT = "entertainment"
    POLITICS = "politics"
    BUSINESS = "business"
    TECHNOLOGY = "technology"
    OTHER = "other"


class PersonaType(str, Enum):
    """Fixed player persona identifiers."""

    SPORTS_FAN = "sports_fan"
    ENTERTAINMENT_FAN = "entertainment_fan"
    CURRENT_AFFAIRS_FAN = "current_affairs_fan"


class Direction(str, Enum):
    """Crossword entry orientation."""

    ACROSS = "across"
    DOWN = "down"


class NewsArticle(BaseModel):
    """Normalized, date-verified news article stored in the date-partitioned cache."""

    article_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    url: str = Field(min_length=1)
    published_at: datetime
    puzzle_date: date
    category: NewsCategory
    publisher: str = Field(min_length=1)
    text: str = Field(min_length=1)
    retrieved_at: datetime

    def to_headline_item(self) -> HeadlineItem:
        """Return a headline-only projection without article body text."""
        return HeadlineItem(
            article_id=self.article_id,
            title=self.title,
            url=self.url,
            published_at=self.published_at,
            puzzle_date=self.puzzle_date,
            category=self.category,
            publisher=self.publisher,
        )


class HeadlineItem(BaseModel):
    """Headline-only news item exposed for non-allowed categories."""

    article_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    url: str = Field(min_length=1)
    published_at: datetime
    puzzle_date: date
    category: NewsCategory
    publisher: str = Field(min_length=1)


class CandidateAnswer(BaseModel):
    """Extracted crossword candidate grounded in a verified news article.

    Note: Does NOT impose an arbitrary 9-character upper cap at extraction time;
    the crossword placement solver determines whether a candidate fits the 9x9 grid.
    """

    answer: str = Field(min_length=3)
    topic: NewsCategory
    article_id: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    published_at: datetime
    evidence_passage: str = Field(min_length=10)
    proposed_clue: str = Field(min_length=5)
    estimated_difficulty: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    familiarity_score: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("answer")
    @classmethod
    def validate_uppercase_alpha(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if len(cleaned) < 3:
            raise ValueError("Candidate answer must be at least 3 letters.")
        if not _UPPERCASE_ALPHA_RE.match(cleaned):
            raise ValueError(
                f"Candidate answer '{value}' must contain only uppercase A-Z characters."
            )
        return cleaned


class CreatorStrategy(BaseModel):
    """Mutable creator parameters tuned by the adaptive learning optimizer."""

    target_familiarity: float = Field(default=0.60, ge=0.1, le=0.95)
    clue_specificity: float = Field(default=0.60, ge=0.1, le=0.95)
    clue_complexity: float = Field(default=0.50, ge=0.1, le=0.95)
    topic_balance_weight: float = Field(default=0.50, ge=0.0, le=1.0)
    prefer_shorter_answers: float = Field(default=0.40, ge=0.0, le=1.0)
    min_confidence: float = Field(default=0.60, ge=0.3, le=0.95)


class CreatorClueEntry(BaseModel):
    """Creator-only crossword entry containing answer, evidence, and source metadata."""

    clue_id: str = Field(min_length=2)
    number: int = Field(ge=1)
    direction: Direction
    row: int = Field(ge=0, le=8)
    col: int = Field(ge=0, le=8)
    answer: str = Field(min_length=3, max_length=9)
    clue: str = Field(min_length=5)
    topic: NewsCategory
    article_id: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    published_at: datetime
    evidence_passage: str = Field(min_length=10)
    estimated_difficulty: float = Field(ge=0.0, le=1.0)
    familiarity_score: float = Field(ge=0.0, le=1.0)

    def to_player_item(self) -> PlayerClueItem:
        """Project to a strictly isolated player-visible clue item."""
        return PlayerClueItem(
            clue_id=self.clue_id,
            number=self.number,
            direction=self.direction,
            row=self.row,
            col=self.col,
            length=len(self.answer),
            clue=self.clue,
            topic=self.topic,
        )


class CreatorPuzzleRecord(BaseModel):
    """Complete creator-side puzzle record (never passed to player agents)."""

    puzzle_id: str = Field(min_length=1)
    puzzle_date: date
    grid: list[list[str]]
    entries: list[CreatorClueEntry]
    strategy_snapshot: CreatorStrategy
    created_at: datetime

    def to_player_view(self) -> PlayerPuzzleView:
        """Return a sanitized player-visible view with zero answer/evidence/strategy data."""
        return PlayerPuzzleView(
            puzzle_id=self.puzzle_id,
            puzzle_date=self.puzzle_date,
            grid_size=len(self.grid),
            clues=[entry.to_player_item() for entry in self.entries],
        )


class PlayerClueItem(BaseModel):
    """Player-visible clue item without answer key, evidence, or creator metadata."""

    clue_id: str = Field(min_length=2)
    number: int = Field(ge=1)
    direction: Direction
    row: int = Field(ge=0, le=8)
    col: int = Field(ge=0, le=8)
    length: int = Field(ge=3, le=9)
    clue: str = Field(min_length=5)
    topic: NewsCategory


class PlayerPuzzleView(BaseModel):
    """Strictly isolated puzzle DTO passed to player personas."""

    puzzle_id: str = Field(min_length=1)
    puzzle_date: date
    grid_size: int = Field(default=9, ge=9, le=9)
    clues: list[PlayerClueItem]


class PlayerNewsContext(BaseModel):
    """Strictly filtered news context permitted for a specific persona."""

    persona: PersonaType
    allowed_categories: list[NewsCategory]
    full_articles: list[NewsArticle]
    headlines_only: list[HeadlineItem]


class ClueAttemptRecord(BaseModel):
    """Deterministic record of a single clue guess by a player persona."""

    clue_id: str
    guess: str
    is_correct: bool
    consecutive_misses_after: int = Field(ge=0)
    permitted_article_count: int = Field(ge=0)
    permitted_headline_count: int = Field(ge=0)


class PersonaPlayResult(BaseModel):
    """Outcome of a single persona playing a puzzle."""

    persona: PersonaType
    puzzle_id: str
    solved_count: int = Field(ge=0, le=8)
    total_clues: int = Field(default=8, ge=1)
    attempts: list[ClueAttemptRecord]
    gave_up: bool
    give_up_threshold: int = Field(ge=1)
    max_consecutive_misses: int = Field(ge=0)


class RoundEvaluation(BaseModel):
    """Aggregated evaluation metrics for one training or evaluation round."""

    round_number: int = Field(ge=1)
    puzzle_date: date
    puzzle_id: str
    persona_results: list[PersonaPlayResult]
    average_solved: float = Field(ge=0.0, le=8.0)
    target_min: float = 5.0
    target_max: float = 6.0
    within_target_band: bool
    observed_difficulty: str


class LearningLogEntry(BaseModel):
    """Single round entry in the automated five-round improvement log."""

    round_number: int = Field(ge=1)
    news_date: date
    persona_solve_counts: dict[str, int]
    average_solved: float
    target_comparison: str
    observed_difficulty: str
    strategy_before: CreatorStrategy
    strategy_after: CreatorStrategy
    reason_for_change: str
