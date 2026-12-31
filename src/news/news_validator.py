"""Validation rules for collected news articles."""

from __future__ import annotations

from datetime import date

from src.core.exceptions import NewsValidationError
from src.core.schemas import NewsArticle

MIN_EVIDENCE_TEXT_CHARS = 80


def validate_article_for_date(article: NewsArticle, expected_date: date) -> None:
    """Validate that an article belongs to *expected_date* and has sufficient evidence."""
    if article.published_at.date() != expected_date or article.puzzle_date != expected_date:
        raise NewsValidationError(
            f"Article '{article.article_id}' published on {article.published_at.date()} "
            f"does not match target puzzle date {expected_date}."
        )
    if len(article.text.strip()) < MIN_EVIDENCE_TEXT_CHARS:
        raise NewsValidationError(
            f"Article '{article.article_id}' has insufficient text ({len(article.text.strip())} chars)."
        )
    if not article.url.startswith(("http://", "https://")):
        raise NewsValidationError(f"Article '{article.article_id}' has invalid source URL.")


def deduplicate_articles(articles: list[NewsArticle]) -> list[NewsArticle]:
    """Deduplicate articles by canonical URL and normalized title."""
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    unique: list[NewsArticle] = []
    for article in articles:
        norm_title = " ".join(article.title.lower().split())
        if article.url in seen_urls or norm_title in seen_titles:
            continue
        seen_urls.add(article.url)
        seen_titles.add(norm_title)
        unique.append(article)
    return unique
