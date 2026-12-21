"""Key-less news MCP server (stdio)."""

from __future__ import annotations

import html
import os
import re
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
import logging
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

TIMEOUT = httpx.Timeout(10.0, connect=5.0)
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; weather-news-assistant/1.0)"}

BBC_FEEDS = {
    "general": "https://feeds.bbci.co.uk/news/rss.xml",
    "world": "https://feeds.bbci.co.uk/news/world/rss.xml",
    "business": "https://feeds.bbci.co.uk/news/business/rss.xml",
    "technology": "https://feeds.bbci.co.uk/news/technology/rss.xml",
    "science": "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
    "health": "https://feeds.bbci.co.uk/news/health/rss.xml",
    "entertainment": "https://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml",
    "politics": "https://feeds.bbci.co.uk/news/politics/rss.xml",
    "sports": "https://feeds.bbci.co.uk/sport/rss.xml",
}
BING_RSS = "https://www.bing.com/news/search"
HN_SEARCH = "https://hn.algolia.com/api/v1/search_by_date"
THENEWSAPI = "https://api.thenewsapi.com/v1/news/all"

logging.getLogger("httpx").setLevel(logging.WARNING)

mcp = MCPServer(
    log_level="WARNING",
    name="keyless-news",
    instructions="Latest headlines and topic news from public RSS feeds (BBC, Bing News) and Hacker News. No API key.",
)


def clean(text: str | None, limit: int = 300) -> str:
    text = re.sub(r"<[^>]+>", " ", html.unescape(text or ""))
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


def iso_date(value: str | None) -> str:
    if not value:
        return ""
    try:
        return parsedate_to_datetime(value).isoformat()
    except (TypeError, ValueError):
        return value


def _get(url: str, **params) -> httpx.Response:
    """GET with one retry on transient network errors (timeouts, dropped connections)."""
    for attempt in range(2):
        try:
            response = httpx.get(url, params=params or None, headers=HEADERS, timeout=TIMEOUT,
                                 follow_redirects=True)
            response.raise_for_status()
            return response
        except (httpx.TimeoutException, httpx.NetworkError):
            if attempt == 1:
                raise
    raise AssertionError("unreachable")


def parse_rss(xml_text: str, default_source: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    articles = []
    for item in root.iter("item"):
        link = item.findtext("link") or ""
        real = parse_qs(urlparse(link).query).get("url")
        source = next((el.text for el in item if el.tag.lower().endswith("source") and el.text), default_source)
        articles.append({
            "title": clean(item.findtext("title"), 200),
            "summary": clean(item.findtext("description")),
            "url": real[0] if real else link,
            "source": source,
            "published": iso_date(item.findtext("pubDate")),
        })
    return [a for a in articles if a["title"]]


def bbc_headlines(category: str, limit: int) -> list[dict]:
    return parse_rss(_get(BBC_FEEDS[category]).text, "BBC News")[:limit]


def bing_news(query: str, limit: int) -> list[dict]:
    text = _get(BING_RSS, q=query, format="rss", setlang="en-US", mkt="en-US", cc="US").text
    return parse_rss(text, "Bing News")[:limit]


def hacker_news(query: str, limit: int) -> list[dict]:
    hits = _get(HN_SEARCH, query=query, tags="story", hitsPerPage=limit).json().get("hits", [])
    return [{
        "title": clean(h.get("title"), 200),
        "summary": clean(h.get("story_text")) or f"{h.get('points', 0)} points, {h.get('num_comments', 0)} comments on Hacker News",
        "url": h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}",
        "source": "Hacker News",
        "published": h.get("created_at", ""),
    } for h in hits if h.get("title")]


def bbc_keyword(query: str, limit: int) -> list[dict]:
    words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]
    found: list[dict] = []
    for category in ("general", "world", "business", "technology", "science"):
        for article in bbc_headlines(category, 50):
            text = f"{article['title']} {article['summary']}".lower()
            if any(w in text for w in words) and article["url"] not in {a["url"] for a in found}:
                found.append(article)
    return found[:limit]


def thenewsapi(query: str, limit: int) -> list[dict]:
    token = os.environ["THENEWSAPI_TOKEN"]
    data = _get(THENEWSAPI, api_token=token, search=query, language="en", limit=min(limit, 3)).json()
    return [{"title": a["title"], "summary": clean(a.get("description") or a.get("snippet")),
             "url": a["url"], "source": a.get("source", "TheNews API"), "published": a.get("published_at", "")}
            for a in data.get("data", [])]


def run_chain(chain: list[tuple[str, Callable[[], list[dict]]]]) -> dict[str, Any]:
    """Try providers in order; return the first non-empty result plus what failed."""
    errors: list[str] = []
    for name, provider in chain:
        try:
            articles = provider()
        except (httpx.HTTPError, ET.ParseError, KeyError, ValueError) as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        if articles:
            return {"articles": articles, "provider": name,
                    "fallback_used": name != chain[0][0], "provider_errors": errors}
        errors.append(f"{name}: no results")
    if all(e.endswith("no results") for e in errors):
        return {"articles": [], "provider": None, "fallback_used": True, "provider_errors": errors}
    raise ToolError("All news providers are unavailable: " + "; ".join(errors))


@mcp.tool()
def get_top_headlines(category: str = "general", limit: int = 5) -> dict[str, Any]:
    """Latest top news headlines.

    Args:
        category: One of general, world, business, technology, science, health, entertainment, politics, sports.
        limit: Number of articles (1-10).
    """
    category = category.lower().strip() if category else "general"
    if category not in BBC_FEEDS:
        category = "general"
    limit = max(1, min(int(limit), 10))
    bing_query = "top stories" if category == "general" else f"{category} news"
    result = run_chain([
        ("BBC News RSS", lambda: bbc_headlines(category, limit)),
        ("Bing News RSS", lambda: bing_news(bing_query, limit)),
    ])
    return {"category": category, **result}


@mcp.tool()
def search_news(query: str, limit: int = 5) -> dict[str, Any]:
    """Recent news articles about a topic, person, company or place.

    Args:
        query: Topic to search for, e.g. "electric cars" or "Kazakhstan".
        limit: Number of articles (1-10).
    """
    if not query or not query.strip():
        raise ToolError("Search query is empty.")
    limit = max(1, min(int(limit), 10))
    chain = [
        ("Bing News RSS", lambda: bing_news(query, limit)),
        ("Hacker News", lambda: hacker_news(query, limit)),
        ("BBC News RSS (keyword filter)", lambda: bbc_keyword(query, limit)),
    ]
    if os.getenv("THENEWSAPI_TOKEN"):
        chain.insert(0, ("TheNews API", lambda: thenewsapi(query, limit)))
    return {"query": query, **run_chain(chain)}


if __name__ == "__main__":
    mcp.run("stdio")
