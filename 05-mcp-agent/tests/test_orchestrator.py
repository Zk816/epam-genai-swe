"""Orchestrator graph tests with a fake MCP toolbox (no servers, no network, no LLM)."""

from agents.mcp_client import MCPServerUnavailable, MCPToolError
from agents.orchestrator import Orchestrator

WEATHER = {
    "location": {"name": "Rome", "country": "Italy"},
    "current": {"temperature_c": 14.0, "feels_like_c": 13.0, "humidity_pct": 70, "wind_speed_kmh": 9,
                "conditions": "Partly cloudy"},
    "daily": [{"date": "2026-12-21", "conditions": "Slight rain", "temp_min_c": 8, "temp_max_c": 15,
               "precipitation_probability_pct": 80}],
    "source": "open-meteo.com", "fallback_used": False,
}
NEWS = {"category": "general", "provider": "BBC News RSS", "fallback_used": False,
        "articles": [{"title": "Big story", "url": "https://bbc.co.uk/1", "source": "BBC News",
                      "published": "", "summary": "Something happened."}]}


class FakeToolbox:
    def __init__(self, fail=None):
        self.calls, self.fail = [], fail or {}

    def call(self, server, tool, args):
        self.calls.append((server, tool, args))
        if server in self.fail:
            raise self.fail[server]
        return (WEATHER if server == "weather" else NEWS), False


def make(fail=None):
    toolbox = FakeToolbox(fail)
    return Orchestrator(toolbox=toolbox, use_llm=False), toolbox


def test_weather_question_routes_only_to_weather():
    orch, tb = make()
    state = orch.run("What's the weather in Rome?")
    assert [c[0] for c in tb.calls] == ["weather"]
    assert tb.calls[0][2] == {"location": "Rome", "forecast_days": 3}
    assert "Rome, Italy" in state["answer"] and "14.0°C" in state["answer"]


def test_combined_question_calls_both_servers():
    orch, tb = make()
    state = orch.run("Weather in Rome and the latest headlines")
    assert sorted(c[0] for c in tb.calls) == ["news", "weather"]
    assert "Big story" in state["answer"] and "Rome" in state["answer"]
    assert any(t.startswith("router") for t in state["trace"])


def test_follow_up_uses_memory():
    orch, tb = make()
    first = orch.run("weather in Rome")
    orch.run("and tomorrow?", history=[{"role": "user", "content": "weather in Rome"},
                                       {"role": "assistant", "content": first["answer"]}],
             memory=first["memory"])
    assert tb.calls[-1][2]["location"] == "Rome"


def test_missing_location_asks_user_without_calling_tools():
    orch, tb = make()
    state = orch.run("Will it rain tomorrow?")
    assert tb.calls == [] and "Which city" in state["answer"]


def test_unavailable_server_gives_clear_error_and_other_results_still_shown():
    orch, _ = make(fail={"weather": MCPServerUnavailable("MCP server 'weather' is unavailable (timeout)")})
    state = orch.run("Weather in Rome and the latest headlines")
    assert "weather service is unavailable" in state["weather_error"]
    assert "Big story" in state["answer"]


def test_tool_error_message_is_passed_through():
    orch, _ = make(fail={"weather": MCPToolError("Error executing tool get_weather: Location 'Xx' was not found.")})
    state = orch.run("weather in Xx")
    assert state["weather_error"] == "Location 'Xx' was not found."
    assert "not found" in state["answer"]


def test_small_talk_needs_no_tools():
    orch, tb = make()
    state = orch.run("hello there")
    assert tb.calls == [] and "weather" in state["answer"].lower()
