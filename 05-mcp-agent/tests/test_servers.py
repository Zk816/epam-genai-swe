"""Unit tests for the MCP server logic (no network: providers are monkeypatched)."""

import httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError

import news_server
import weather_server

BING_SAMPLE = """<?xml version="1.0" encoding="utf-8" ?>
<rss version="2.0" xmlns:News="https://www.bing.com/news/search?q=x&amp;format=rss"><channel>
<item><title>EV sales &amp; prices</title>
<link>http://www.bing.com/news/apiclick.aspx?ref=FexRss&amp;aid=&amp;url=https%3a%2f%2fexample.com%2fev&amp;c=1</link>
<description>&lt;b&gt;Electric&lt;/b&gt; cars are   selling.</description>
<pubDate>Sun, 21 Dec 2026 01:00:00 GMT</pubDate><News:Source>Example Times</News:Source></item>
</channel></rss>"""


def test_rss_parsing_unwraps_bing_links_and_cleans_html():
    [article] = news_server.parse_rss(BING_SAMPLE, "Bing News")
    assert article["title"] == "EV sales & prices"
    assert article["url"] == "https://example.com/ev"
    assert article["summary"] == "Electric cars are selling."
    assert article["source"] == "Example Times"
    assert article["published"].startswith("2026-12-21T01:00")


def test_news_chain_falls_back_to_next_provider(monkeypatch):
    def broken(*_):
        raise httpx.ConnectTimeout("timed out")

    monkeypatch.setattr(news_server, "bing_news", broken)
    monkeypatch.setattr(news_server, "hacker_news", lambda q, n: [{"title": "HN story", "summary": "", "url": "u",
                                                                    "source": "Hacker News", "published": ""}])
    result = news_server.search_news("rust", 3)
    assert result["provider"] == "Hacker News" and result["fallback_used"]
    assert "Bing News RSS: ConnectTimeout" in result["provider_errors"][0]


def test_news_all_providers_down_raises_tool_error(monkeypatch):
    def broken(*_):
        raise httpx.ConnectError("offline")

    for name in ("bbc_headlines", "bing_news"):
        monkeypatch.setattr(news_server, name, broken)
    with pytest.raises(ToolError, match="All news providers are unavailable"):
        news_server.get_top_headlines("world", 3)


def test_unknown_category_defaults_to_general(monkeypatch):
    seen = {}
    monkeypatch.setattr(news_server, "bbc_headlines", lambda c, n: seen.setdefault("c", c) and [
        {"title": "t", "summary": "", "url": "u", "source": "BBC News", "published": ""}])
    assert news_server.get_top_headlines("gardening", 1)["category"] == "general"


PLACE = {"name": "Rome", "country": "Italy", "region": "Lazio", "latitude": 41.9, "longitude": 12.5,
         "timezone": "Europe/Rome"}


def test_weather_falls_back_to_wttr(monkeypatch):
    monkeypatch.setattr(weather_server, "_geocode", lambda name: PLACE)

    def broken(*_):
        raise httpx.ConnectTimeout("timed out")

    monkeypatch.setattr(weather_server, "_open_meteo", broken)
    monkeypatch.setattr(weather_server, "_wttr", lambda place, days: {"current": {"temperature_c": 12.0},
                                                                     "daily": [], "timezone": "Europe/Rome"})
    result = weather_server.get_weather("Rome", 2)
    assert result["fallback_used"] and result["source"] == "wttr.in (fallback)"
    assert result["current"]["temperature_c"] == 12.0


def test_weather_all_providers_down(monkeypatch):
    monkeypatch.setattr(weather_server, "_geocode", lambda name: PLACE)

    def broken(*_):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(weather_server, "_open_meteo", broken)
    monkeypatch.setattr(weather_server, "_wttr", broken)
    with pytest.raises(ToolError, match="All weather providers are unavailable"):
        weather_server.get_weather("Rome")


def test_wmo_codes():
    assert weather_server.describe(0) == "Clear sky"
    assert weather_server.describe(95) == "Thunderstorm"
    assert weather_server.describe(None) == "Unknown"
