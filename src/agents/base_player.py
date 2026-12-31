"""Common stateless player interface with deterministic miss tracking."""

from __future__ import annotations

import re
from abc import ABC

from pydantic import BaseModel, Field

from src.agents.information_access import (
    PERSONA_POLICIES,
    AnswerVerifier,
    InformationAccessFilter,
)
from src.core.exceptions import InformationAccessViolationError
from src.core.llm_client import LLMClient
from src.core.schemas import (
    ClueAttemptRecord,
    PersonaPlayResult,
    PersonaType,
    PlayerClueItem,
    PlayerNewsContext,
    PlayerPuzzleView,
)

_ALPHA_RE = re.compile(r"[^A-Z]")


class PlayerGuessResponse(BaseModel):
    """Structured LLM output for a single crossword clue guess."""

    guess: str = Field(min_length=1)
    reasoning: str = ""


class BasePlayer(ABC):
    """Stateless fixed player persona with deterministic Python rule enforcement."""

    persona_type: PersonaType

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm = llm_client
        self._policy = PERSONA_POLICIES[self.persona_type]

    @property
    def give_up_threshold(self) -> int:
        return self._policy.give_up_threshold

    def _persona_system_prompt(self) -> str:
        allowed = ", ".join(c.value for c in sorted(self._policy.allowed_full_categories, key=lambda x: x.value))
        return (
            f"You are playing a 9x9 news crossword as the '{self.persona_type.value}' persona. "
            f"You have full articles only for [{allowed}] and headlines only for other categories. "
            f"Return a single uppercase A-Z word matching the exact clue length."
        )

    def _build_clue_prompt(
        self,
        clue: PlayerClueItem,
        puzzle_view: PlayerPuzzleView,
        news_context: PlayerNewsContext,
    ) -> str:
        articles_block = "\n".join(
            f"- [{a.category.value}] {a.title}: {a.text}"
            for a in news_context.full_articles
        ) or "(none)"
        headlines_block = "\n".join(
            f"- [{h.category.value}] {h.title}"
            for h in news_context.headlines_only
        ) or "(none)"

        return (
            f"Puzzle Date: {puzzle_view.puzzle_date.isoformat()}\n"
            f"Clue ID: {clue.clue_id} ({clue.direction.value})\n"
            f"Topic: {clue.topic.value}\n"
            f"Required Length: {clue.length} letters\n"
            f"Clue: {clue.clue}\n\n"
            f"Full Articles Available:\n{articles_block}\n\n"
            f"Other Category Headlines:\n{headlines_block}\n\n"
            f"Propose a single {clue.length}-letter uppercase A-Z answer."
        )

    def _propose_guess(
        self,
        clue: PlayerClueItem,
        puzzle_view: PlayerPuzzleView,
        news_context: PlayerNewsContext,
    ) -> str:
        prompt = self._build_clue_prompt(clue, puzzle_view, news_context)
        response = self._llm.generate_structured(
            prompt=prompt,
            response_model=PlayerGuessResponse,
            system_prompt=self._persona_system_prompt(),
            temperature=0.2,
        )
        return _ALPHA_RE.sub("", response.guess.strip().upper())

    def play(
        self,
        puzzle_view: PlayerPuzzleView,
        news_context: PlayerNewsContext,
        verifier: AnswerVerifier,
    ) -> PersonaPlayResult:
        """Play *puzzle_view* statelessly using only *news_context* and *verifier*."""
        if news_context.persona != self.persona_type:
            raise InformationAccessViolationError(
                f"Context persona '{news_context.persona.value}' does not match "
                f"player '{self.persona_type.value}'."
            )
        if verifier.puzzle_id != puzzle_view.puzzle_id:
            raise InformationAccessViolationError("Verifier puzzle_id mismatch.")

        InformationAccessFilter.assert_valid_context(news_context)

        solved_count = 0
        consecutive_misses = 0
        max_consecutive_misses = 0
        gave_up = False
        attempts: list[ClueAttemptRecord] = []

        for clue in puzzle_view.clues:
            if consecutive_misses >= self.give_up_threshold:
                gave_up = True
                break

            guess = self._propose_guess(clue, puzzle_view, news_context)
            verified = verifier.verify_once(clue.clue_id, guess)
            is_correct = (len(guess) == clue.length) and verified

            if is_correct:
                solved_count += 1
                consecutive_misses = 0
            else:
                consecutive_misses += 1
                if consecutive_misses > max_consecutive_misses:
                    max_consecutive_misses = consecutive_misses

            attempts.append(
                ClueAttemptRecord(
                    clue_id=clue.clue_id,
                    guess=guess,
                    is_correct=is_correct,
                    consecutive_misses_after=consecutive_misses,
                    permitted_article_count=len(news_context.full_articles),
                    permitted_headline_count=len(news_context.headlines_only),
                )
            )

            if consecutive_misses >= self.give_up_threshold:
                gave_up = True
                break

        return PersonaPlayResult(
            persona=self.persona_type,
            puzzle_id=puzzle_view.puzzle_id,
            solved_count=solved_count,
            total_clues=len(puzzle_view.clues),
            attempts=attempts,
            gave_up=gave_up,
            give_up_threshold=self.give_up_threshold,
            max_consecutive_misses=max_consecutive_misses,
        )
