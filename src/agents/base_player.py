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
    Direction,
    PersonaPlayResult,
    PersonaType,
    PlayerClueItem,
    PlayerNewsContext,
    PlayerPuzzleView,
)

_ALPHA_RE = re.compile(r"[^A-Z]")


class PlayerBoardState:
    """Player-visible partial board tracking only confirmed crossing letters."""

    def __init__(self, grid_size: int = 9) -> None:
        self._grid_size = grid_size
        self._cells: list[list[str]] = [["_" for _ in range(grid_size)] for _ in range(grid_size)]

    def reveal_entry(self, clue: PlayerClueItem, confirmed_answer: str) -> None:
        """Record confirmed letters onto the player's visible board."""
        dr = 0 if clue.direction == Direction.ACROSS else 1
        dc = 1 if clue.direction == Direction.ACROSS else 0
        for idx, ch in enumerate(confirmed_answer):
            self._cells[clue.row + idx * dr][clue.col + idx * dc] = ch

    def pattern_for(self, clue: PlayerClueItem) -> str:
        """Return space-separated partial letter pattern (e.g. 'A L _ U _')."""
        dr = 0 if clue.direction == Direction.ACROSS else 1
        dc = 1 if clue.direction == Direction.ACROSS else 0
        letters = [
            self._cells[clue.row + idx * dr][clue.col + idx * dc]
            for idx in range(clue.length)
        ]
        return " ".join(letters)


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

    def _order_clues(self, clues: list[PlayerClueItem]) -> list[PlayerClueItem]:
        """Prioritize clues matching the persona's full-article categories deterministically."""
        allowed = self._policy.allowed_full_categories
        return sorted(
            clues,
            key=lambda c: (0 if c.topic in allowed else 1, c.number, c.direction.value),
        )

    def _build_clue_prompt(
        self,
        clue: PlayerClueItem,
        puzzle_view: PlayerPuzzleView,
        news_context: PlayerNewsContext,
        pattern: str = "",
    ) -> str:
        articles_block = "\n".join(
            f"- [{a.category.value}] {a.title}: {a.text}"
            for a in news_context.full_articles
        ) or "(none)"
        headlines_block = "\n".join(
            f"- [{h.category.value}] {h.title}"
            for h in news_context.headlines_only
        ) or "(none)"
        pattern_display = pattern or " ".join("_" for _ in range(clue.length))

        return (
            f"Puzzle Date: {puzzle_view.puzzle_date.isoformat()}\n"
            f"Clue ID: {clue.clue_id} ({clue.direction.value})\n"
            f"Topic: {clue.topic.value}\n"
            f"Required Length: {clue.length} letters\n"
            f"Current Crossing Pattern: {pattern_display}\n"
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
        pattern: str = "",
    ) -> str:
        prompt = self._build_clue_prompt(clue, puzzle_view, news_context, pattern=pattern)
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

        board = PlayerBoardState(grid_size=puzzle_view.grid_size)
        solved_count = 0
        consecutive_misses = 0
        max_consecutive_misses = 0
        gave_up = False
        attempts: list[ClueAttemptRecord] = []

        for clue in self._order_clues(puzzle_view.clues):
            if consecutive_misses >= self.give_up_threshold:
                gave_up = True
                break

            pattern = board.pattern_for(clue)
            guess = self._propose_guess(clue, puzzle_view, news_context, pattern=pattern)
            verified, confirmed_word = verifier.verify_and_reveal(clue.clue_id, guess)
            is_correct = (len(guess) == clue.length) and verified

            if is_correct and confirmed_word is not None:
                board.reveal_entry(clue, confirmed_word)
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
