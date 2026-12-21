"""Router agent: understands the user's question and decides which workers to call."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

NEWS_CATEGORIES = ["general", "world", "business", "technology", "science",
                   "health", "entertainment", "politics", "sports"]
WHEN_VALUES = ["now", "today", "tomorrow", "weekend", "week"]


@dataclass
class Plan:
    intents: list[str] = field(default_factory=list)
    location: str | None = None
    when: str = "now"
    news_topic: str | None = None
    news_category: str = "general"
    clarification: str | None = None
    method: str = "llm"

    @property
    def forecast_days(self) -> int:
        return 7 if self.when in {"weekend", "week"} else 3

    def to_dict(self) -> dict:
        return {**asdict(self), "forecast_days": self.forecast_days}


ROUTER_PROMPT = f"""You are the router of a weather & news assistant. Read the conversation and the
user's latest message and output ONLY a JSON object with these keys:

- "intents": list containing "weather" and/or "news" (empty list for greetings or other topics)
- "location": city/place for weather, e.g. "Paris" or "Almaty, Kazakhstan" (null if none)
- "when": one of {WHEN_VALUES} - the time the weather question is about
- "news_topic": specific topic to search news for, e.g. "electric cars" (null for general headlines)
- "news_category": one of {NEWS_CATEGORIES} (use "general" unless clearly another)

Rules:
- Resolve follow-ups with the REMEMBERED CONTEXT: "and tomorrow?" keeps the previous location and
  intent; "what about Berlin?" keeps the previous intent with a new location; "more about that"
  keeps the previous news topic.
- Rain, snow, temperature, umbrella, jacket, forecast, wind -> "weather".
- Headlines, news, what's happening, latest on X -> "news".
- A question can need both, e.g. "weather in Rome and news about Italy".
- Do not invent a location; use null if none is given or remembered."""

WEATHER_WORDS = r"weather|forecast|temperature|rain|raining|snow|sunny|cloudy|wind|windy|umbrella|hot|cold|degrees|storm|jacket|humid"
NEWS_WORDS = r"news|headline|headlines|happening|latest|stories|article|articles"
GENERIC_TOPICS = {"", "news", "latest", "latest news", "headlines", "top", "top news",
                  "top headlines", "general", "today", "world news", "breaking news"}


def _clean_topic(topic: str | None) -> str | None:
    if not topic:
        return None
    topic = topic.strip().strip("?.!\"'")
    return None if topic.lower() in GENERIC_TOPICS else topic


def rule_based_plan(question: str, memory: dict) -> Plan:
    """Deterministic fallback: keyword intent detection + regex entity extraction."""
    q = question.strip()
    low = q.lower()
    intents = []
    if re.search(rf"\b({WEATHER_WORDS})\b", low):
        intents.append("weather")
    if re.search(rf"\b({NEWS_WORDS})\b", low):
        intents.append("news")

    loc_match = re.search(r"\b(?:in|for|at)\s+([A-Za-z][\w\-' ]*?(?:,\s*[A-Za-z][\w ]*)?)"
                          r"(?=\s+(?:today|tomorrow|this|next|now|and|on|over)\b|[?.!,]|$)", q)
    location = loc_match.group(1).strip() if loc_match else None
    about = re.search(r"\b(?:about|on|regarding)\s+(.+?)(?:[?.!]|$)", q, re.IGNORECASE)
    topic = _clean_topic(about.group(1)) if about and "news" in intents else None

    if not intents:
        follow = re.search(r"what about\s+(.+?)[?.!]*$|^and\s+(.+?)[?.!]*$", low)
        if follow and memory.get("last_intents"):
            intents = list(memory["last_intents"])
            target = (follow.group(1) or follow.group(2) or "").strip()
            if "weather" in intents and target not in WHEN_VALUES:
                location = location or target.title()
            elif "news" in intents and target not in WHEN_VALUES:
                topic = _clean_topic(target)

    when = next((w for w in ["tomorrow", "weekend", "week", "today"] if w in low), "now")
    category = next((c for c in NEWS_CATEGORIES[1:] if c in low or (c == "sports" and "sport" in low)), "general")
    return Plan(intents=intents, location=location, when=when, news_topic=topic,
                news_category=category, method="rules")


def _parse_llm_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in router output: {text[:200]!r}")
    return json.loads(match.group(0))


def llm_plan(llm: BaseChatModel, question: str, history: list[dict], memory: dict) -> Plan:
    convo = "\n".join(f"{m['role'].upper()}: {m['content'][:400]}" for m in history[-6:]) or "(none)"
    remembered = json.dumps({k: memory.get(k) for k in ("last_intents", "last_location", "last_topic", "last_when")})
    prompt = (f"CONVERSATION SO FAR:\n{convo}\n\nREMEMBERED CONTEXT: {remembered}\n\n"
              f"LATEST USER MESSAGE: {question}\n\nJSON:")
    raw = llm.invoke([SystemMessage(ROUTER_PROMPT), HumanMessage(prompt)]).content
    data = _parse_llm_json(raw if isinstance(raw, str) else str(raw))
    intents = [i for i in data.get("intents") or [] if i in {"weather", "news"}]
    when = data.get("when") if data.get("when") in WHEN_VALUES else "now"
    category = data.get("news_category") if data.get("news_category") in NEWS_CATEGORIES else "general"
    location = data.get("location") or None
    return Plan(intents=intents, location=str(location).strip() if location else None, when=when,
                news_topic=_clean_topic(data.get("news_topic")), news_category=category, method="llm")


CATEGORY_ALIASES = {"tech": "technology", "sport": "sports", "economy": "business", "finance": "business",
                    "international": "world", "global": "world", "movies": "entertainment"}


def finalize(plan: Plan, memory: dict) -> Plan:
    """Fill gaps from memory and decide whether we must ask the user something."""
    if plan.news_topic:
        words = plan.news_topic.lower().replace("news", "").replace("headlines", "").strip()
        category = CATEGORY_ALIASES.get(words, words)
        if category in NEWS_CATEGORIES:
            plan.news_category, plan.news_topic = category, None
    if "weather" in plan.intents and not plan.location:
        plan.location = memory.get("last_location")
        if not plan.location:
            plan.clarification = "Which city or place would you like the weather for?"
    return plan


def route(llm: BaseChatModel | None, question: str, history: list[dict], memory: dict) -> tuple[Plan, str | None]:
    """Returns (plan, error message if the LLM router failed and rules were used)."""
    error = None
    if llm is not None:
        try:
            return finalize(llm_plan(llm, question, history, memory), memory), None
        except Exception as exc:
            error = f"LLM router failed ({type(exc).__name__}: {exc}); used keyword rules instead"
    return finalize(rule_based_plan(question, memory), memory), error


def update_memory(memory: dict, plan: Plan) -> dict:
    new = dict(memory)
    if plan.intents:
        new["last_intents"] = plan.intents
    if "weather" in plan.intents and plan.location:
        new["last_location"] = plan.location
        new["last_when"] = plan.when
    if "news" in plan.intents:
        new["last_topic"] = plan.news_topic
    return new
