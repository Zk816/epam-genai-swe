"""Weather & News Assistant – Streamlit UI."""

from __future__ import annotations

import time
from datetime import datetime

import pandas as pd
import streamlit as st

from agents.mcp_client import MCPToolbox
from agents.orchestrator import Orchestrator
from agents.settings import SETTINGS

st.set_page_config(page_title="Weather & News Assistant", page_icon=":material/partly_cloudy_day:", layout="wide")

SUGGESTIONS = {
    ":blue[:material/partly_cloudy_day:] Weather in Almaty": "What's the weather in Almaty?",
    ":violet[:material/umbrella:] Rain in London tomorrow?": "Will it rain tomorrow in London?",
    ":orange[:material/newspaper:] Latest headlines": "What are the latest headlines?",
    ":green[:material/travel_explore:] Weather + news": "What's the weather in Tokyo and the latest technology news?",
}


@st.cache_resource
def get_toolbox() -> MCPToolbox:
    return MCPToolbox()


@st.cache_resource
def get_orchestrator(use_llm: bool) -> Orchestrator:
    return Orchestrator(toolbox=get_toolbox(), use_llm=use_llm)


@st.cache_data(ttl=60, show_spinner=False)
def server_health() -> dict:
    return get_toolbox().health()


def render_weather(w: dict) -> None:
    loc, cur = w["location"], w["current"]
    with st.container(border=True):
        st.markdown(f"**:material/location_on: {loc['name']}, {loc['country']}** "
                    f":gray[· {cur['conditions']} · source: {w['source']}]")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Temperature", f"{cur['temperature_c']:.0f} °C")
        c2.metric("Feels like", f"{cur['feels_like_c']:.0f} °C")
        c3.metric("Humidity", f"{cur['humidity_pct']:.0f} %")
        c4.metric("Wind", f"{cur['wind_speed_kmh']:.0f} km/h")
        df = pd.DataFrame([{
            "Day": datetime.fromisoformat(d["date"]).strftime("%a %d %b"),
            "Conditions": d["conditions"],
            "Min °C": d["temp_min_c"], "Max °C": d["temp_max_c"],
            "Rain/snow chance": (d["precipitation_probability_pct"] or 0) / 100,
            "Precip. mm": d["precipitation_mm"],
        } for d in w["daily"]])
        st.dataframe(df, hide_index=True, width="stretch", column_config={
            "Rain/snow chance": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
            "Min °C": st.column_config.NumberColumn(format="%.1f"),
            "Max °C": st.column_config.NumberColumn(format="%.1f"),
        })


def render_news(n: dict) -> None:
    label = f"News about “{n['query']}”" if n.get("query") else f"Top headlines · {n.get('category', 'general')}"
    with st.container(border=True):
        st.markdown(f"**:material/newspaper: {label}** :gray[· source: {n.get('provider')}]")
        for a in n["articles"]:
            when = ""
            if a.get("published"):
                try:
                    when = datetime.fromisoformat(a["published"].replace("Z", "+00:00")).strftime("%d %b %H:%M")
                except ValueError:
                    when = a["published"]
            st.markdown(f"**[{a['title']}]({a['url']})**  \n:gray[{a['source']} · {when}]  \n{a['summary']}")


def render_extras(msg: dict) -> None:
    for err in msg.get("errors", []):
        st.warning(err, icon=":material/error:")
    if msg.get("weather"):
        render_weather(msg["weather"])
    if msg.get("news") and msg["news"].get("articles"):
        render_news(msg["news"])
    if msg.get("trace"):
        with st.expander("Orchestration trace", icon=":material/account_tree:"):
            for step in msg["trace"]:
                st.markdown(f"- `{step}`")


with st.sidebar:
    st.header(":material/hub: System")
    use_llm = st.toggle("Use local LLM", value=True,
                        help=f"Ollama `{SETTINGS.model}` for intent parsing and answers. "
                             "Off = keyword router + template answers (works without Ollama).")
    st.caption(f"LLM: `{SETTINGS.model}` via Ollama" if use_llm else "LLM disabled: rule-based mode")

    st.subheader("MCP servers", divider="gray")
    with st.spinner("Checking MCP servers…"):
        health = server_health()
    for name, info in health.items():
        cfg = get_toolbox().servers[name]
        if info["ok"]:
            st.markdown(f":green[:material/check_circle:] **{name}** · {', '.join(f'`{t}`' for t in info['tools'])}")
        else:
            st.markdown(f":red[:material/cancel:] **{name}** · unavailable")
        st.caption(cfg.description)

    st.subheader("Session", divider="gray")
    memory = st.session_state.get("memory", {})
    st.caption(f"Remembered location: **{memory.get('last_location') or '–'}**  \n"
               f"Remembered news topic: **{memory.get('last_topic') or '–'}**")
    col1, col2 = st.columns(2)
    if col1.button("Clear chat", icon=":material/delete:", width="stretch"):
        st.session_state.messages, st.session_state.memory = [], {}
        st.rerun()
    if col2.button("Clear cache", icon=":material/cached:", width="stretch"):
        get_toolbox().clear_cache()
        server_health.clear()
        st.toast("MCP response cache cleared")

st.title(":material/partly_cloudy_day: Weather & News Assistant")
st.caption("Ask about the weather anywhere or the latest news. Agents route your question to MCP servers "
           "(Open-Meteo for weather, BBC/Bing/Hacker News for news). No API keys needed.")

st.session_state.setdefault("messages", [])
st.session_state.setdefault("memory", {})

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_extras(msg)

prompt = st.chat_input("Ask about weather or news…", submit_mode="disable")
if not st.session_state.messages:
    pills = st.empty()
    selected = pills.pills("Try asking:", list(SUGGESTIONS), label_visibility="collapsed")
    if selected:
        prompt = SUGGESTIONS[selected]
    if prompt:
        pills.empty()

if prompt:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    orchestrator = get_orchestrator(use_llm)
    final: dict = {"trace": []}
    with st.chat_message("assistant"):
        started = time.perf_counter()
        status = st.status(":shimmer[Routing your question]", type="compact")
        events = orchestrator.stream(prompt, history, st.session_state.memory)

        def tokens():
            for event in events:
                if event[0] == "update":
                    _, node, delta = event
                    final.update({k: v for k, v in delta.items() if k != "trace"})
                    final["trace"] += delta.get("trace", [])
                    with status:
                        for step in delta.get("trace", []):
                            st.markdown(f"**{node}** · `{step}`")
                else:
                    yield event[1]

        streamed = st.write_stream(tokens())
        answer = final.get("answer") or (streamed if isinstance(streamed, str) else "")
        if not streamed:
            st.markdown(answer)
        status.update(label=f"Done in {time.perf_counter() - started:.1f}s · "
                            f"{' + '.join(final.get('plan', {}).get('intents') or ['chat'])}",
                      state="complete")
        msg = {"role": "assistant", "content": answer, "trace": final["trace"],
               "weather": final.get("weather"), "news": final.get("news"),
               "errors": [e for e in (final.get("weather_error"), final.get("news_error")) if e]}
        render_extras(msg)

    st.session_state.memory = final.get("memory", st.session_state.memory)
    st.session_state.messages.append(msg)
