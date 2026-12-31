"""Persona information-access enforcement and single-shot answer verification."""

from __future__ import annotations

from dataclasses import dataclass

from src.core.exceptions import InformationAccessViolationError
from src.core.schemas import (
    CreatorPuzzleRecord,
    HeadlineItem,
    NewsArticle,
    NewsCategory,
    PersonaType,
    PlayerNewsContext,
)


@dataclass(frozen=True)
class PersonaPolicy:
    """Immutable access and give-up policy for a fixed player persona."""

    persona: PersonaType
    allowed_full_categories: frozenset[NewsCategory]
    give_up_threshold: int


PERSONA_POLICIES: dict[PersonaType, PersonaPolicy] = {
    PersonaType.SPORTS_FAN: PersonaPolicy(
        persona=PersonaType.SPORTS_FAN,
        allowed_full_categories=frozenset({NewsCategory.SPORTS}),
        give_up_threshold=3,
    ),
    PersonaType.ENTERTAINMENT_FAN: PersonaPolicy(
        persona=PersonaType.ENTERTAINMENT_FAN,
        allowed_full_categories=frozenset({NewsCategory.ENTERTAINMENT}),
        give_up_threshold=4,
    ),
    PersonaType.CURRENT_AFFAIRS_FAN: PersonaPolicy(
        persona=PersonaType.CURRENT_AFFAIRS_FAN,
        allowed_full_categories=frozenset(
            {NewsCategory.POLITICS, NewsCategory.BUSINESS, NewsCategory.TECHNOLOGY}
        ),
        give_up_threshold=6,
    ),
}


class InformationAccessFilter:
    """Builds strictly isolated PlayerNewsContext objects per persona policy."""

    @staticmethod
    def build_context(
        persona: PersonaType,
        articles: list[NewsArticle],
    ) -> PlayerNewsContext:
        """Partition *articles* into full text (allowed) vs. headlines only (other)."""
        policy = PERSONA_POLICIES[persona]
        full_articles: list[NewsArticle] = []
        headlines_only: list[HeadlineItem] = []

        for article in articles:
            if article.category in policy.allowed_full_categories:
                full_articles.append(article)
            else:
                headlines_only.append(article.to_headline_item())

        return PlayerNewsContext(
            persona=persona,
            allowed_categories=sorted(policy.allowed_full_categories, key=lambda c: c.value),
            full_articles=full_articles,
            headlines_only=headlines_only,
        )

    @staticmethod
    def assert_valid_context(context: PlayerNewsContext) -> None:
        """Verify that *context* obeys its persona's category restrictions."""
        policy = PERSONA_POLICIES[context.persona]
        for article in context.full_articles:
            if article.category not in policy.allowed_full_categories:
                raise InformationAccessViolationError(
                    f"Persona '{context.persona.value}' cannot access full article in "
                    f"category '{article.category.value}'."
                )


class AnswerVerifier:
    """Bounded, single-check-per-clue verifier owned by Python evaluation code.

    Prevents exposing the answer key or an unrestricted oracle to player LLMs.
    """

    def __init__(self, puzzle: CreatorPuzzleRecord) -> None:
        self._puzzle_id = puzzle.puzzle_id
        self.__answers: dict[str, str] = {
            entry.clue_id: entry.answer for entry in puzzle.entries
        }
        self._checked_clues: set[str] = set()

    @property
    def puzzle_id(self) -> str:
        return self._puzzle_id

    def verify_once(self, clue_id: str, guess: str) -> bool:
        """Verify a single guess for *clue_id*; rejects repeated oracle probing."""
        if clue_id not in self.__answers:
            raise InformationAccessViolationError(f"Unknown clue_id '{clue_id}'.")
        if clue_id in self._checked_clues:
            raise InformationAccessViolationError(
                f"Clue '{clue_id}' has already been verified; repeated probing is forbidden."
            )
        self._checked_clues.add(clue_id)
        normalized = guess.strip().upper()
        return normalized == self.__answers[clue_id]

    def verify_and_reveal(self, clue_id: str, guess: str) -> tuple[bool, str | None]:
        """Verify *guess* once and return the confirmed word ONLY when *guess* is exact."""
        is_correct = self.verify_once(clue_id, guess)
        if is_correct:
            return True, self.__answers[clue_id]
        return False, None
