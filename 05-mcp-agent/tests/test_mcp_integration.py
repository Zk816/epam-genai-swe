"""Integration tests: start the real MCP servers over stdio through the client."""

from functools import lru_cache

import httpx
import pytest

from agents.mcp_client import MCPToolbox, MCPToolError


@lru_cache(maxsize=1)
def online() -> bool:
    try:
        httpx.get("https://api.open-meteo.com/v1/forecast?latitude=0&longitude=0", timeout=15)
        return True
    except httpx.HTTPError:
        return False


@pytest.fixture(scope="module")
def toolbox():
    return MCPToolbox()


def test_servers_start_and_expose_tools(toolbox):
    health = toolbox.health()
    assert health["weather"] == {"ok": True, "tools": ["geocode_location", "get_weather"]}
    assert health["news"] == {"ok": True, "tools": ["get_top_headlines", "search_news"]}


@pytest.mark.skipif(not online(), reason="no internet connection")
def test_live_weather_and_cache(toolbox):
    data, cached = toolbox.call("weather", "get_weather", {"location": "Berlin", "forecast_days": 2})
    assert data["location"]["country"] == "Germany" and len(data["daily"]) == 2
    assert isinstance(data["current"]["temperature_c"], (int, float))
    _, cached_again = toolbox.call("weather", "get_weather", {"location": "Berlin", "forecast_days": 2})
    assert not cached and cached_again


@pytest.mark.skipif(not online(), reason="no internet connection")
def test_live_unknown_city_is_tool_error(toolbox):
    with pytest.raises(MCPToolError, match="not found"):
        toolbox.call("weather", "get_weather", {"location": "Qwxzzzt"})


@pytest.mark.skipif(not online(), reason="no internet connection")
def test_live_headlines(toolbox):
    data, _ = toolbox.call("news", "get_top_headlines", {"category": "world", "limit": 3})
    assert data["articles"] and all(a["title"] and a["url"].startswith("http") for a in data["articles"])
