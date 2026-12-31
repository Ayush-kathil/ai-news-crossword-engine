"""End-to-end news collector coordinating providers, extraction, validation, and cache."""

from __future__ import annotations

from datetime import date, datetime, timezone

from src.core.config import NewsSourceConfig
from src.core.exceptions import NewsCollectionError, NewsValidationError
from src.core.logging import get_logger
from src.core.schemas import NewsArticle
from src.news.article_extractor import ArticleExtractor
from src.news.cache import NewsCache
from src.news.news_validator import deduplicate_articles, validate_article_for_date
from src.news.normalizer import canonicalize_url, compute_article_id
from src.news.source_registry import NewsProvider

logger = get_logger("news.collector")


class NewsCollector:
    """Collects, normalizes, validates, and caches date-specific news articles."""

    def __init__(
        self,
        provider: NewsProvider,
        extractor: ArticleExtractor,
        cache: NewsCache,
    ) -> None:
        self._provider = provider
        self._extractor = extractor
        self._cache = cache

    def collect_for_date(
        self,
        puzzle_date: date,
        sources: list[NewsSourceConfig],
        use_cache: bool = True,
        fetch_full_text: bool = True,
    ) -> list[NewsArticle]:
        """Return validated articles for *puzzle_date*, using cache when available."""
        if use_cache and self._cache.has_date(puzzle_date):
            cached = self._cache.load(puzzle_date)
            logger.info("Loaded %d cached articles for %s", len(cached), puzzle_date.isoformat())
            return cached

        raw_items = self._provider.fetch_items(sources)
        retrieved_at = datetime.now(timezone.utc)
        candidates: list[NewsArticle] = []

        for item in raw_items:
            if item.published_at.date() != puzzle_date:
                continue
            try:
                clean_url = canonicalize_url(item.url)
                text = (
                    self._extractor.extract_text(clean_url, fallback_summary=item.summary_text)
                    if fetch_full_text
                    else item.summary_text
                )
                article = NewsArticle(
                    article_id=compute_article_id(clean_url, puzzle_date),
                    title=item.title,
                    url=clean_url,
                    published_at=item.published_at,
                    puzzle_date=puzzle_date,
                    category=item.category,
                    publisher=item.publisher,
                    text=text,
                    retrieved_at=retrieved_at,
                )
                validate_article_for_date(article, puzzle_date)
                candidates.append(article)
            except NewsValidationError as exc:
                logger.debug("Rejected article '%s': %s", item.title, exc)

        unique_articles = deduplicate_articles(candidates)
        if not unique_articles:
            raise NewsCollectionError(
                f"No valid articles found for puzzle date {puzzle_date.isoformat()}."
            )

        self._cache.save(puzzle_date, unique_articles)
        logger.info("Collected and cached %d articles for %s", len(unique_articles), puzzle_date.isoformat())
        return unique_articles
