"""Timestamp normalization, URL canonicalization, and article deduplication."""

from __future__ import annotations

import hashlib
import re
from datetime import date, datetime, timezone
from urllib.parse import urlparse, urlunparse

from bs4 import BeautifulSoup
from dateutil import parser as date_parser

from src.core.exceptions import NewsValidationError

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_timestamp(raw_timestamp: str | datetime) -> datetime:
    """Parse and normalize a timestamp string or datetime to UTC."""
    if isinstance(raw_timestamp, datetime):
        dt = raw_timestamp
    else:
        try:
            dt = date_parser.parse(raw_timestamp)
        except (ValueError, TypeError, OverflowError) as exc:
            raise NewsValidationError(
                f"Invalid publication timestamp '{raw_timestamp}': {exc}"
            ) from exc

    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def canonicalize_url(url: str) -> str:
    """Normalize URL by stripping fragments and trailing whitespace."""
    parsed = urlparse(url.strip())
    if not parsed.scheme or not parsed.netloc:
        raise NewsValidationError(f"Invalid article URL '{url}'.")
    clean_path = parsed.path.rstrip("/") or "/"
    return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), clean_path, "", parsed.query, ""))


def clean_html_text(raw_html_or_text: str) -> str:
    """Strip HTML tags and normalize whitespace."""
    if not raw_html_or_text:
        return ""
    soup = BeautifulSoup(raw_html_or_text, "html.parser")
    text = soup.get_text(separator=" ")
    return _WHITESPACE_RE.sub(" ", text).strip()


def compute_article_id(canonical_url: str, puzzle_date: date) -> str:
    """Compute a deterministic article ID from canonical URL and puzzle date."""
    digest = hashlib.sha256(f"{puzzle_date.isoformat()}::{canonical_url}".encode("utf-8")).hexdigest()
    return f"art_{digest[:16]}"
