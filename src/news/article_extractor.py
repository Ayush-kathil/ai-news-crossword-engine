"""Article text extraction respecting robots.txt, timeouts, and paywalls."""

from __future__ import annotations

from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

from src.core.logging import get_logger
from src.news.normalizer import clean_html_text

logger = get_logger("news.article_extractor")


class ArticleExtractor:
    """Extracts readable article text without bypassing paywalls or robots policies."""

    def __init__(
        self,
        timeout_seconds: float = 15.0,
        user_agent: str = "AINewsCrosswordEngine/0.1",
        respect_robots: bool = True,
    ) -> None:
        self._timeout = timeout_seconds
        self._user_agent = user_agent
        self._respect_robots = respect_robots
        self._robots_cache: dict[str, RobotFileParser | None] = {}

    def _is_allowed_by_robots(self, url: str) -> bool:
        if not self._respect_robots:
            return True
        parsed = urlparse(url)
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        if robots_url not in self._robots_cache:
            rp = RobotFileParser()
            try:
                with httpx.Client(timeout=min(self._timeout, 5.0), follow_redirects=True) as client:
                    resp = client.get(robots_url, headers={"User-Agent": self._user_agent})
                if resp.status_code == 200:
                    rp.parse(resp.text.splitlines())
                    self._robots_cache[robots_url] = rp
                else:
                    self._robots_cache[robots_url] = None
            except httpx.HTTPError:
                self._robots_cache[robots_url] = None

        cached = self._robots_cache[robots_url]
        if cached is None:
            return True
        return cached.can_fetch(self._user_agent, url)

    def extract_text(self, url: str, fallback_summary: str = "") -> str:
        """Fetch and extract paragraph text from *url*, falling back to *fallback_summary*."""
        if not self._is_allowed_by_robots(url):
            logger.info("Skipping full-text fetch disallowed by robots.txt: %s", url)
            return fallback_summary

        try:
            with httpx.Client(timeout=self._timeout, follow_redirects=True) as client:
                resp = client.get(url, headers={"User-Agent": self._user_agent})
            if resp.status_code in (401, 402, 403, 429):
                logger.info("Access restricted (%d) for %s; using feed summary.", resp.status_code, url)
                return fallback_summary
            resp.raise_for_status()
            extracted = self.extract_paragraphs_from_html(resp.text)
            return extracted if len(extracted) >= len(fallback_summary) else fallback_summary
        except httpx.HTTPError as exc:
            logger.debug("Article fetch failed for %s: %s", url, type(exc).__name__)
            return fallback_summary

    @staticmethod
    def extract_paragraphs_from_html(html: str) -> str:
        """Extract clean body text from HTML <article> or <p> tags."""
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
            tag.decompose()
        container = soup.find("article") or soup
        paragraphs = [
            clean_html_text(p.get_text(" "))
            for p in container.find_all("p")
        ]
        joined = " ".join(p for p in paragraphs if len(p) >= 25)
        return joined.strip()
