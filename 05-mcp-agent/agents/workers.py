"""Worker agents: each one talks to one MCP server and returns structured data or a clear error."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .mcp_client import MCPServerUnavailable, MCPToolbox, MCPToolError
from .router import Plan


@dataclass
class WorkerResult:
    data: dict[str, Any] | None
    error: str | None
    trace: str


def _clean_tool_error(exc: Exception) -> str:
    return str(exc).replace("Error executing tool get_weather: ", "").replace(
        "Error executing tool search_news: ", "").replace("Error executing tool get_top_headlines: ", "")


def weather_worker(toolbox: MCPToolbox, plan: Plan) -> WorkerResult:
    args = {"location": plan.location, "forecast_days": plan.forecast_days}
    try:
        data, cached = toolbox.call("weather", "get_weather", args)
    except MCPToolError as exc:
        return WorkerResult(None, _clean_tool_error(exc), f"weather.get_weather({args}) -> tool error")
    except MCPServerUnavailable as exc:
        return WorkerResult(None, f"The weather service is unavailable right now. {exc}",
                            f"weather.get_weather({args}) -> server unavailable")
    note = " (cached)" if cached else ""
    if data.get("fallback_used"):
        note += f" (fallback provider: {data.get('source')})"
    return WorkerResult(data, None, f"weather.get_weather({args}) -> {data['location']['name']}, "
                                    f"{data['current']['temperature_c']}°C{note}")


def news_worker(toolbox: MCPToolbox, plan: Plan, limit: int = 5) -> WorkerResult:
    if plan.news_topic:
        tool, args = "search_news", {"query": plan.news_topic, "limit": limit}
    else:
        tool, args = "get_top_headlines", {"category": plan.news_category, "limit": limit}
    try:
        data, cached = toolbox.call("news", tool, args)
    except MCPToolError as exc:
        return WorkerResult(None, _clean_tool_error(exc), f"news.{tool}({args}) -> tool error")
    except MCPServerUnavailable as exc:
        return WorkerResult(None, f"The news service is unavailable right now. {exc}",
                            f"news.{tool}({args}) -> server unavailable")
    if not data.get("articles"):
        return WorkerResult(data, f"No recent articles found for '{plan.news_topic}'.",
                            f"news.{tool}({args}) -> 0 articles")
    note = " (cached)" if cached else ""
    if data.get("fallback_used"):
        note += " (fallback provider)"
    return WorkerResult(data, None, f"news.{tool}({args}) -> {len(data['articles'])} articles "
                                    f"from {data['provider']}{note}")
