"""Date-partitioned news cache for reproducible training and evaluation."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from src.core.exceptions import ConfigurationError
from src.core.schemas import NewsArticle


class NewsCache:
    """Stores and loads verified articles partitioned by YYYY-MM-DD."""

    def __init__(self, cache_dir: Path) -> None:
        self._cache_dir = cache_dir

    def date_file(self, puzzle_date: date) -> Path:
        """Return the JSON cache path for *puzzle_date*."""
        return self._cache_dir / puzzle_date.isoformat() / "articles.json"

    def has_date(self, puzzle_date: date) -> bool:
        """Return True if cached articles exist for *puzzle_date*."""
        return self.date_file(puzzle_date).exists()

    def save(self, puzzle_date: date, articles: list[NewsArticle]) -> Path:
        """Persist normalized articles for *puzzle_date*."""
        path = self.date_file(puzzle_date)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [article.model_dump(mode="json") for article in articles]
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def load(self, puzzle_date: date) -> list[NewsArticle]:
        """Load cached articles for *puzzle_date*."""
        path = self.date_file(puzzle_date)
        if not path.exists():
            raise FileNotFoundError(f"No cached news found for {puzzle_date.isoformat()} at {path}.")
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [NewsArticle.model_validate(item) for item in raw]


def ensure_disjoint_dates(train_dates: list[date], eval_dates: list[date]) -> None:
    """Verify training and evaluation news dates are strictly disjoint."""
    overlap = set(train_dates).intersection(eval_dates)
    if overlap:
        formatted = ", ".join(sorted(d.isoformat() for d in overlap))
        raise ConfigurationError(
            f"Evaluation dates must be distinct from training dates. Overlapping dates: {formatted}"
        )
