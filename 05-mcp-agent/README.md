# Weather & News Assistant

Module 5, Practical Task 1.

A Streamlit chat app that answers questions about the weather and the latest news. An agent
orchestrator built with LangGraph decides what the user is asking for and calls the matching MCP
server: one for weather (Open-Meteo) and one for news. No API keys are needed. The LLM runs
locally through Ollama.

## Setup

You need Python 3.10+ and [Ollama](https://ollama.com).

```bash
python -m venv .venv
.venv\Scripts\activate          # on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5-coder:7b
streamlit run app.py
```

The app opens at http://localhost:8501. You don't start the MCP servers yourself: the app
launches them over stdio using the settings in `mcp_config/servers.json`.

If Ollama is not running, turn off "Use local LLM" in the sidebar. The app then routes
questions with keyword rules and builds answers from a template, so weather and news still work.

Optional environment variables:

- `LLM_MODEL`: Ollama model to use (default `qwen2.5-coder:7b`)
- `OLLAMA_BASE_URL`: default `http://localhost:11434`
- `NEWS_LIMIT`: number of articles per request (default 5)
- `THENEWSAPI_TOKEN`: if set, TheNews API is tried first for topic searches

## Usage examples

- "What's the weather in Almaty?"
- "Will it rain tomorrow in London?"
- "What's the weather in Rome this week?"
- "What are the latest headlines?"
- "Latest technology news"
- "Any news about electric cars?"
- "What's the weather in Tokyo and the latest tech news?" (calls both servers)

Follow-up questions use the previous context. After "weather in Almaty", you can ask
"will it snow tomorrow?" or "what about Paris?" without repeating the city or the question.
If no city is known yet, the assistant asks for one.

## Architecture

```
user question
     │
  router ──────────────► decides intent (weather / news / both / other)
     │                   and extracts city, day, news topic or category
     ├── weather_agent ──► weather MCP server ──► Open-Meteo (fallback: wttr.in)
     ├── news_agent ─────► news MCP server ─────► BBC RSS, Bing News RSS, Hacker News
     │   (run in parallel when both are needed)
  responder ───────────► writes the final answer from the collected data
```

- `agents/router.py`: the LLM returns a JSON plan with the intent and parameters. The plan uses
  the chat history and the remembered location and topic, so follow-ups work. If the LLM fails
  or returns invalid JSON, regex/keyword rules are used instead.
- `agents/workers.py`: the weather and news agents. Each one calls one MCP tool and turns
  failures into readable messages.
- `agents/orchestrator.py`: the LangGraph `StateGraph` that connects router → workers →
  responder. The responder uses the LLM, or a template when the LLM is unavailable.
- `agents/mcp_client.py`: starts the MCP servers over stdio (official `mcp` SDK) and handles
  timeouts, one retry, and a response cache (10 minutes for weather, 5 for news).
- `app.py`: the Streamlit UI. It has a chat with history, shows the orchestration steps while
  the answer is generated, and displays a weather card (current values plus a daily forecast
  table) and news cards (headline, link, source, time, summary). The sidebar shows MCP server
  status.

MCP tools:

| Server  | Tool                                         |
|---------|----------------------------------------------|
| weather | `geocode_location(name)`                     |
| weather | `get_weather(location, forecast_days=3)`     |
| news    | `get_top_headlines(category, limit)`         |
| news    | `search_news(query, limit)`                  |

### Error handling

- Every HTTP request inside the servers is retried once on network errors.
- If Open-Meteo doesn't respond, the weather server uses wttr.in.
- For headlines, BBC is tried first, then Bing. For topic search, the order is Bing,
  Hacker News, then BBC filtered by keyword.
- If an MCP server can't be started or doesn't answer in time, the user gets a clear message,
  and results from the other server are still shown.
- An unknown city or empty search results produce a normal message, not a crash.

## Notes on data sources

The task suggests TheNews API, GNews or NewsAPI. I tried all three without a key, and each one
returned an "API key missing / invalid token" error. Since the app must work without keys, I used
public RSS feeds (BBC, Bing News) and the Hacker News search API. TheNews API is still supported
when `THENEWSAPI_TOKEN` is set.

For weather, I wrote a small Open-Meteo MCP server in Python (`mcp_servers/weather_server.py`),
so the project only needs Python. The community server
[cmer81/open-meteo-mcp](https://github.com/cmer81/open-meteo-mcp) (Node.js) is listed in
`mcp_config/servers.json` as an alternative, but the app doesn't use it.

## Project structure

```
app.py
agents/        orchestrator, router, workers, MCP client, settings
mcp_config/    servers.json
mcp_servers/   weather_server.py, news_server.py
tests/         pytest tests
requirements.txt
README.md
video_link.txt
```

## Tests

```bash
pytest -q
```

The router, server and orchestrator tests run without network access, using mocks. The
integration test starts the real MCP servers and is skipped when there is no internet connection.

## Limitations

- A local 7B model is slow (about 5–20 s per answer) and can sometimes misread a value. The
  weather card always shows the exact numbers from the API.
- News summaries are short, because they come from RSS descriptions. BBC headlines are
  mostly UK-focused.
- One location per question.
- Units are metric (°C, km/h, mm).
- Chat memory is kept only in the browser session.
