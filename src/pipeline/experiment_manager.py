"""Shared experiment orchestration helpers for puzzle creation and persona play."""

from __future__ import annotations

from datetime import date

from src.agents.current_affairs_player import CurrentAffairsFanPlayer
from src.agents.entertainment_player import EntertainmentFanPlayer
from src.agents.information_access import AnswerVerifier, InformationAccessFilter
from src.agents.sports_player import SportsFanPlayer
from src.core.config import AppConfig
from src.core.exceptions import ConfigurationError
from src.core.llm_client import LLMClient
from src.core.schemas import (
    CandidateAnswer,
    CreatorPuzzleRecord,
    CreatorStrategy,
    NewsArticle,
    PersonaPlayResult,
)
from src.crossword.grid_builder import CrosswordGridBuilder
from src.intelligence.answer_selector import select_candidates
from src.intelligence.clue_generator import ClueGenerator
from src.intelligence.entity_extractor import EntityExtractor
from src.news.collector import NewsCollector


def validate_distinct_dates(dates: list[date], label: str) -> None:
    """Ensure all dates in *dates* are unique."""
    if len(set(dates)) != len(dates):
        raise ConfigurationError(f"All {label} dates must be distinct: {[d.isoformat() for d in dates]}")


def build_puzzle_for_date(
    puzzle_date: date,
    puzzle_id: str,
    strategy: CreatorStrategy,
    config: AppConfig,
    news_collector: NewsCollector,
    entity_extractor: EntityExtractor,
    clue_generator: ClueGenerator,
    grid_builder: CrosswordGridBuilder,
) -> tuple[list[NewsArticle], CreatorPuzzleRecord]:
    """Collect news, extract/refine grounded candidates, and build a validated 9x9 puzzle."""
    articles = news_collector.collect_for_date(
        puzzle_date=puzzle_date,
        sources=config.sources,
        use_cache=True,
        fetch_full_text=True,
    )
    article_map = {a.article_id: a for a in articles}

    raw_candidates = entity_extractor.extract_from_articles(articles, strategy)
    selected = select_candidates(raw_candidates, strategy)

    refined: list[CandidateAnswer] = []
    for cand in selected:
        art = article_map.get(cand.article_id)
        if art is not None:
            refined.append(clue_generator.refine_clue(cand, art, strategy))
        else:
            refined.append(cand)

    puzzle = grid_builder.build(
        candidates=refined,
        strategy=strategy,
        puzzle_date=puzzle_date,
        puzzle_id=puzzle_id,
    )
    return articles, puzzle


def run_all_personas(
    puzzle: CreatorPuzzleRecord,
    articles: list[NewsArticle],
    player_llm: LLMClient,
) -> list[PersonaPlayResult]:
    """Run all three fixed personas independently on *puzzle*."""
    player_view = puzzle.to_player_view()
    players = [
        SportsFanPlayer(player_llm),
        EntertainmentFanPlayer(player_llm),
        CurrentAffairsFanPlayer(player_llm),
    ]
    results: list[PersonaPlayResult] = []
    for player in players:
        ctx = InformationAccessFilter.build_context(player.persona_type, articles)
        verifier = AnswerVerifier(puzzle)
        results.append(player.play(player_view, ctx, verifier))
    return results
