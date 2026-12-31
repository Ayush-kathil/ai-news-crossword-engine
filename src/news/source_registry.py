"""Configurable news provider interface and safe RSS/Atom feed parser."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

import defusedxml.ElementTree as DefusedET
import httpx
from pydantic import BaseModel

from src.core.config import NewsSourceConfig
from src.core.exceptions import NewsCollectionError
from src.core.logging import get_logger
from src.core.schemas import NewsCategory
from src.news.normalizer import clean_html_text, normalize_timestamp

logger = get_logger("news.source_registry")


class RawFeedItem(BaseModel):
    """Unvalidated item parsed from an RSS/Atom feed or news API."""

    title: str
    url: str
    published_at: datetime
    category: NewsCategory
    publisher: str
    summary_text: str = ""


class NewsProvider(ABC):
    """Abstract provider interface so news sources can be swapped cleanly."""

    @abstractmethod
    def fetch_items(self, sources: list[NewsSourceConfig]) -> list[RawFeedItem]:
        """Fetch raw feed items from the configured sources."""


class RSSNewsProvider(NewsProvider):
    """Fetches and parses RSS 2.0 / Atom feeds using defusedxml and httpx."""

    def __init__(self, timeout_seconds: float = 20.0, user_agent: str = "AINewsCrosswordEngine/0.1") -> None:
        self._timeout = timeout_seconds
        self._headers = {"User-Agent": user_agent}

    def fetch_items(self, sources: list[NewsSourceConfig]) -> list[RawFeedItem]:
        items: list[RawFeedItem] = []
        for source in sources:
            if not source.enabled:
                continue
            try:
                with httpx.Client(timeout=self._timeout, follow_redirects=True) as client:
                    resp = client.get(source.url, headers=self._headers)
                resp.raise_for_status()
                parsed = self.parse_feed_xml(
                    xml_content=resp.text,
                    category=source.category,
                    publisher=source.name,
                )
                items.extend(parsed)
            except (httpx.HTTPError, NewsCollectionError) as exc:
                logger.warning("Failed to fetch feed '%s': %s", source.name, exc)
        return items

    @staticmethod
    def parse_feed_xml(
        xml_content: str,
        category: NewsCategory,
        publisher: str,
    ) -> list[RawFeedItem]:
        """Parse RSS 2.0 or Atom XML safely using defusedxml."""
        try:
            root = DefusedET.fromstring(xml_content)
        except Exception as exc:
            raise NewsCollectionError(f"Malformed XML feed from {publisher}: {exc}") from exc

        items: list[RawFeedItem] = []
        # RSS 2.0 <channel><item>
        rss_items = root.findall(".//item")
        for node in rss_items:
            title = clean_html_text(_text(node, "title"))
            link = _text(node, "link").strip()
            pub_raw = _text(node, "pubDate") or _text(node, "published") or _text(node, "updated")
            desc = clean_html_text(_text(node, "description") or _text(node, "summary"))
            if not (title and link and pub_raw):
                continue
            try:
                pub_dt = normalize_timestamp(pub_raw)
            except Exception:
                continue
            items.append(
                RawFeedItem(
                    title=title,
                    url=link,
                    published_at=pub_dt,
                    category=category,
                    publisher=publisher,
                    summary_text=desc,
                )
            )

        # Atom <entry>
        atom_ns = "{http://www.w3.org/2005/Atom}"
        for entry in root.findall(f".//{atom_ns}entry"):
            title = clean_html_text(_text(entry, f"{atom_ns}title"))
            link_el = entry.find(f"{atom_ns}link")
            link = (link_el.attrib.get("href", "") if link_el is not None else "").strip()
            pub_raw = _text(entry, f"{atom_ns}published") or _text(entry, f"{atom_ns}updated")
            desc = clean_html_text(_text(entry, f"{atom_ns}summary") or _text(entry, f"{atom_ns}content"))
            if not (title and link and pub_raw):
                continue
            try:
                pub_dt = normalize_timestamp(pub_raw)
            except Exception:
                continue
            items.append(
                RawFeedItem(
                    title=title,
                    url=link,
                    published_at=pub_dt,
                    category=category,
                    publisher=publisher,
                    summary_text=desc,
                )
            )

        return items


def _text(node: Any, tag: str) -> str:
    child = node.find(tag)
    if child is not None and child.text:
        return child.text
    return ""
