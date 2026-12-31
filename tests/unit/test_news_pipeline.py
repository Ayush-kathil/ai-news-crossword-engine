"""Unit tests for news normalization, RSS parsing, validation, and date-partitioned cache."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from src.core.config import NewsSourceConfig
from src.core.exceptions import ConfigurationError, NewsCollectionError, NewsValidationError
from src.core.schemas import NewsArticle, NewsCategory
from src.news.article_extractor import ArticleExtractor
from src.news.cache import NewsCache, ensure_disjoint_dates
from src.news.collector import NewsCollector
from src.news.news_validator import deduplicate_articles, validate_article_for_date
from src.news.normalizer import canonicalize_url, normalize_timestamp
from src.news.source_registry import NewsProvider, RSSNewsProvider, RawFeedItem


def test_normalize_timestamp_and_url() -> None:
    dt = normalize_timestamp("Wed, 30 Dec 2026 15:30:00 +0530")
    assert dt.tzinfo == timezone.utc
    assert dt.hour == 10 and dt.minute == 0
    assert canonicalize_url("HTTPS://Example.COM/news/story/#top") == "https://example.com/news/story"


def test_parse_rss_xml() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>BBC Sport</title>
        <item>
          <title>Arsenal win thriller</title>
          <link>https://bbc.co.uk/sport/1</link>
          <pubDate>Wed, 30 Dec 2026 10:00:00 GMT</pubDate>
          <description>&lt;p&gt;Arsenal scored three goals in London.&lt;/p&gt;</description>
        </item>
      </channel>
    </rss>"""
    items = RSSNewsProvider.parse_feed_xml(xml, NewsCategory.SPORTS, "BBC Sport")
    assert len(items) == 1
    assert items[0].title == "Arsenal win thriller"
    assert items[0].published_at.date() == date(2026, 12, 30)


def test_validate_article_rejects_wrong_date_and_short_text() -> None:
    now = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)
    article = NewsArticle(
        article_id="art_1",
        title="Test",
        url="https://example.com/1",
        published_at=now,
        puzzle_date=date(2026, 12, 30),
        category=NewsCategory.TECH if hasattr(NewsCategory, "TECH") else NewsCategory.TECHNOLOGY,
        publisher="Pub",
        text="A" * 100,
        retrieved_at=now,
    )
    validate_article_for_date(article, date(2026, 12, 30))
    with pytest.raises(NewsValidationError):
        validate_article_for_date(article, date(2026, 12, 31))

    short = article.model_copy(update={"text": "Too short"})
    with pytest.raises(NewsValidationError):
        validate_article_for_date(short, date(2026, 12, 30))


def test_deduplicate_and_cache_and_disjoint_dates(tmp_path: Path) -> None:
    now = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)
    a1 = NewsArticle(
        article_id="art_1",
        title="Same Title",
        url="https://example.com/a",
        published_at=now,
        puzzle_date=date(2026, 12, 30),
        category=NewsCategory.BUSINESS,
        publisher="Pub",
        text="Valid article body text that is comfortably longer than eighty characters for testing.",
        retrieved_at=now,
    )
    a2 = a1.model_copy(update={"article_id": "art_2", "url": "https://example.com/b"})
    deduped = deduplicate_articles([a1, a2])
    assert len(deduped) == 1

    cache = NewsCache(tmp_path / "news_cache")
    cache.save(date(2026, 12, 30), deduped)
    loaded = cache.load(date(2026, 12, 30))
    assert loaded[0].article_id == "art_1"

    ensure_disjoint_dates([date(2026, 12, 25)], [date(2026, 12, 30)])
    with pytest.raises(ConfigurationError):
        ensure_disjoint_dates([date(2026, 12, 30)], [date(2026, 12, 30)])


class _StubProvider(NewsProvider):
    def __init__(self, items: list[RawFeedItem]) -> None:
        self._items = items

    def fetch_items(self, sources: list[NewsSourceConfig]) -> list[RawFeedItem]:
        return self._items


def test_news_collector_caches_by_date(tmp_path: Path) -> None:
    target = date(2026, 12, 30)
    provider = _StubProvider(
        [
            RawFeedItem(
                title="Tech breakthrough in robotics",
                url="https://example.com/tech/1",
                published_at=datetime(2026, 12, 30, 9, 0, tzinfo=timezone.utc),
                category=NewsCategory.TECHNOLOGY,
                publisher="TechDaily",
                summary_text="Engineers unveiled a new autonomous robotics platform in Zurich on Wednesday morning.",
            )
        ]
    )
    collector = NewsCollector(
        provider=provider,
        extractor=ArticleExtractor(respect_robots=False),
        cache=NewsCache(tmp_path / "cache"),
    )
    sources = [NewsSourceConfig(name="TechDaily", url="https://example.com/rss", category=NewsCategory.TECHNOLOGY)]
    first = collector.collect_for_date(target, sources, use_cache=True, fetch_full_text=False)
    assert len(first) == 1
    assert (tmp_path / "cache" / "2026-12-30" / "articles.json").exists()


def test_rss_provider_atom_malformed_xml_and_http_failures() -> None:
    atom_xml = """<?xml version="1.0" encoding="utf-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <title>Atom Tech Story</title>
        <link href="https://example.com/atom/1"/>
        <published>2026-12-30T11:00:00Z</published>
        <summary>Detailed Atom summary text exceeding minimum length.</summary>
      </entry>
      <entry>
        <title>Bad Date Entry</title>
        <link href="https://example.com/atom/2"/>
        <published>not-a-valid-date</published>
      </entry>
    </feed>"""
    atom_items = RSSNewsProvider.parse_feed_xml(atom_xml, NewsCategory.TECHNOLOGY, "AtomPub")
    assert len(atom_items) == 1
    assert atom_items[0].title == "Atom Tech Story"

    with pytest.raises(NewsCollectionError, match="Malformed XML"):
        RSSNewsProvider.parse_feed_xml("<rss><unclosed>", NewsCategory.OTHER, "BrokenFeed")

    def _mock_transport(request: httpx.Request) -> httpx.Response:
        if "broken" in str(request.url):
            raise httpx.ReadTimeout("timeout", request=request)
        return httpx.Response(200, request=request, text=atom_xml)

    transport = httpx.MockTransport(_mock_transport)
    orig_client = httpx.Client

    def _patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_client(*args, **kwargs)

    sources = [
        NewsSourceConfig(name="Disabled", url="https://example.com/off", category=NewsCategory.OTHER, enabled=False),
        NewsSourceConfig(name="Broken", url="https://example.com/broken", category=NewsCategory.OTHER, enabled=True),
        NewsSourceConfig(name="Working", url="https://example.com/ok", category=NewsCategory.TECHNOLOGY, enabled=True),
    ]
    with patch("src.news.source_registry.httpx.Client", side_effect=_patched_client):
        fetched = RSSNewsProvider().fetch_items(sources)
    assert len(fetched) == 1
    assert fetched[0].publisher == "Working"


def test_article_extractor_robots_paywall_timeout_and_html_cleaning() -> None:
    html_page = (
        "<html><body><nav>Menu links</nav><script>var x=1;</script>"
        "<article><p>Short.</p>"
        "<p>Researchers in Zurich announced a major battery breakthrough on Wednesday morning.</p>"
        "<p>The new solid-state cell doubles energy density while cutting charging time.</p>"
        "</article></body></html>"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/robots.txt"):
            return httpx.Response(200, request=request, text="User-agent: *\nDisallow: /private/\n")
        if "/paywall" in url:
            return httpx.Response(403, request=request)
        if "/timeout" in url:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, request=request, text=html_page)

    transport = httpx.MockTransport(_handler)
    orig_client = httpx.Client

    def _patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_client(*args, **kwargs)

    extractor = ArticleExtractor(respect_robots=True)
    with patch("src.news.article_extractor.httpx.Client", side_effect=_patched_client):
        # 1. Disallowed by robots.txt -> returns fallback
        assert extractor.extract_text("https://example.com/private/story", "fallback") == "fallback"
        # 2. HTTP 403 -> returns fallback
        assert extractor.extract_text("https://example.com/paywall", "fallback") == "fallback"
        # 3. Timeout -> returns fallback
        assert extractor.extract_text("https://example.com/timeout", "fallback") == "fallback"
        # 4. Valid HTML -> extracts clean article paragraphs without nav/script/short p
        extracted = extractor.extract_text("https://example.com/public/story", "fallback")
        assert "Researchers in Zurich" in extracted
        assert "Menu links" not in extracted
        assert "Short." not in extracted
