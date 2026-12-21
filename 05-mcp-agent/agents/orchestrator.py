"""LangGraph orchestrator (router -> parallel workers -> responder)."""

from __future__ import annotations

import json
import operator
from datetime import date
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

from .mcp_client import MCPToolbox
from .router import Plan, route, update_memory
from .settings import SETTINGS
from .workers import news_worker, weather_worker


class AgentState(TypedDict, total=False):
    question: str
    history: list[dict]
    memory: dict
    plan: dict
    weather: dict | None
    weather_error: str | None
    news: dict | None
    news_error: str | None
    answer: str
    trace: Annotated[list[str], operator.add]


RESPONDER_PROMPT = """You are a friendly weather & news assistant. Answer the user's latest message
using ONLY the DATA provided (live results from weather and news services). Today is {today}.

Guidelines:
- Weather: start with a direct answer (e.g. "Yes, rain is likely tomorrow in Rome: 80% chance").
  Mention temperature in °C, conditions, and what matters for the question. For "tomorrow" use
  the second entry of daily_forecast. humidity_pct is air humidity, NOT the chance of rain; the
  chance of rain/snow is precipitation_probability_pct in daily_forecast.
- News: the app shows the full article list (titles, links, summaries) as cards under your
  answer, so do NOT list every article. Give a 2-4 sentence overview of the main stories,
  mentioning sources by name. Do not invent details beyond the titles and summaries.
- The app also shows a weather card with the numbers, so keep the weather text short.
- If a service returned an ERROR, say so clearly in one sentence and answer the rest.
- If the user asked something unrelated to weather or news, reply briefly and explain you can
  help with current weather, forecasts and the latest news.
- Be concise. No preamble like "Based on the data"."""


def _compact_weather(w: dict, when: str) -> dict:
    return {"location": f"{w['location']['name']}, {w['location']['country']}",
            "current": w["current"], "daily_forecast": w["daily"], "question_is_about": when,
            "source": w["source"]}


def _compact_news(n: dict) -> dict:
    return {"query": n.get("query") or n.get("category"), "provider": n.get("provider"),
            "articles": [{k: a[k] for k in ("title", "url", "source", "published", "summary")}
                         for a in n["articles"]]}


def build_data_block(state: AgentState) -> str:
    plan = state.get("plan", {})
    data: dict[str, Any] = {}
    if "weather" in plan.get("intents", []):
        data["weather"] = (_compact_weather(state["weather"], plan.get("when", "now"))
                           if state.get("weather") else {"ERROR": state.get("weather_error")})
    if "news" in plan.get("intents", []):
        data["news"] = (_compact_news(state["news"]) if state.get("news") and state["news"].get("articles")
                        else {"ERROR": state.get("news_error")})
    return json.dumps(data, ensure_ascii=False, indent=1) if data else "(no data needed)"


def template_answer(state: AgentState) -> str:
    """Deterministic answer used when the LLM is unavailable."""
    plan = state.get("plan", {})
    parts = []
    if plan.get("clarification"):
        return plan["clarification"]
    if "weather" in plan.get("intents", []):
        w = state.get("weather")
        if w:
            c = w["current"]
            parts.append(f"**{w['location']['name']}, {w['location']['country']}**: {c['conditions']}, "
                         f"{c['temperature_c']}°C (feels like {c['feels_like_c']}°C), wind {c['wind_speed_kmh']} km/h.")
            for d in w["daily"][:3]:
                parts.append(f"- {d['date']}: {d['conditions']}, {d['temp_min_c']}…{d['temp_max_c']}°C, "
                             f"rain chance {d['precipitation_probability_pct']}%")
        else:
            parts.append(f"⚠️ {state.get('weather_error')}")
    if "news" in plan.get("intents", []):
        n = state.get("news")
        if n and n.get("articles"):
            parts.append("**Latest news:**")
            parts += [f"{i}. **[{a['title']}]({a['url']})** — {a['source']}" for i, a in enumerate(n["articles"], 1)]
        else:
            parts.append(f"⚠️ {state.get('news_error')}")
    return "\n".join(parts) or "I can tell you the current weather, forecasts and the latest news. What would you like to know?"


class Orchestrator:
    def __init__(self, toolbox: MCPToolbox | None = None, llm: BaseChatModel | None = None,
                 router_llm: BaseChatModel | None = None, use_llm: bool = True):
        self.toolbox = toolbox or MCPToolbox()
        if use_llm:
            self.llm = llm or ChatOllama(model=SETTINGS.model, base_url=SETTINGS.ollama_base_url,
                                         temperature=0.2, client_kwargs={"timeout": SETTINGS.llm_timeout_s})
            self.router_llm = router_llm or ChatOllama(model=SETTINGS.model, base_url=SETTINGS.ollama_base_url,
                                                       temperature=0, format="json",
                                                       client_kwargs={"timeout": SETTINGS.llm_timeout_s})
        else:
            self.llm = self.router_llm = None
        self.graph = self._build()

    def router_node(self, state: AgentState) -> dict:
        memory = state.get("memory", {})
        plan, error = route(self.router_llm, state["question"], state.get("history", []), memory)
        trace = [f"router ({plan.method}): intents={plan.intents or ['chat']}, location={plan.location}, "
                 f"when={plan.when}, topic={plan.news_topic}, category={plan.news_category}"]
        if error:
            trace.append(error)
        if plan.clarification:
            trace.append(f"router: missing information -> ask user: {plan.clarification}")
        return {"plan": plan.to_dict(), "memory": update_memory(memory, plan), "trace": trace}

    def weather_node(self, state: AgentState) -> dict:
        result = weather_worker(self.toolbox, Plan(**_plan_fields(state["plan"])))
        return {"weather": result.data, "weather_error": result.error, "trace": [result.trace]}

    def news_node(self, state: AgentState) -> dict:
        result = news_worker(self.toolbox, Plan(**_plan_fields(state["plan"])), SETTINGS.news_limit)
        return {"news": result.data, "news_error": result.error, "trace": [result.trace]}

    def responder_node(self, state: AgentState) -> dict:
        plan = state.get("plan", {})
        if plan.get("clarification"):
            return {"answer": plan["clarification"], "trace": ["responder: asked a clarifying question"]}
        if self.llm is None:
            return {"answer": template_answer(state), "trace": ["responder: template (LLM disabled)"]}
        messages = [SystemMessage(RESPONDER_PROMPT.format(today=date.today().isoformat()))]
        for m in state.get("history", [])[-6:]:
            messages.append(HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"][:1500]))
        messages.append(HumanMessage(f"DATA:\n{build_data_block(state)}\n\nUSER MESSAGE: {state['question']}"))
        try:
            answer = self.llm.invoke(messages).content
            return {"answer": answer, "trace": ["responder: LLM aggregated the results"]}
        except Exception as exc:
            return {"answer": template_answer(state),
                    "trace": [f"responder: LLM failed ({type(exc).__name__}); used template answer"]}

    @staticmethod
    def dispatch(state: AgentState) -> list[str]:
        plan = state["plan"]
        if plan.get("clarification"):
            return ["responder"]
        targets = [{"weather": "weather_agent", "news": "news_agent"}[i] for i in plan["intents"]]
        return targets or ["responder"]

    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("router", self.router_node)
        g.add_node("weather_agent", self.weather_node)
        g.add_node("news_agent", self.news_node)
        g.add_node("responder", self.responder_node)
        g.add_edge(START, "router")
        g.add_conditional_edges("router", self.dispatch, ["weather_agent", "news_agent", "responder"])
        g.add_edge("weather_agent", "responder")
        g.add_edge("news_agent", "responder")
        g.add_edge("responder", END)
        return g.compile()

    def initial_state(self, question: str, history: list[dict], memory: dict) -> AgentState:
        return {"question": question, "history": history, "memory": memory, "trace": [],
                "weather": None, "news": None, "weather_error": None, "news_error": None}

    def run(self, question: str, history: list[dict] | None = None, memory: dict | None = None) -> AgentState:
        return self.graph.invoke(self.initial_state(question, history or [], memory or {}))

    def stream(self, question: str, history: list[dict] | None = None, memory: dict | None = None):
        """Yields ("update", node_name, state_delta) and ("token", text) events; for the UI."""
        state = self.initial_state(question, history or [], memory or {})
        for mode, payload in self.graph.stream(state, stream_mode=["updates", "messages"]):
            if mode == "updates":
                for node, delta in payload.items():
                    yield "update", node, delta or {}
            elif mode == "messages":
                chunk, meta = payload
                if meta.get("langgraph_node") == "responder" and getattr(chunk, "content", ""):
                    yield "token", chunk.content


def _plan_fields(plan: dict) -> dict:
    return {k: v for k, v in plan.items() if k != "forecast_days"}
