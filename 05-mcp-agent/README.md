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

The app has four layers: the Streamlit UI, the LangGraph orchestrator with its agents, an MCP
client, and two MCP servers that call the public APIs.

```mermaid
flowchart TB
    subgraph UI["Streamlit UI - app.py"]
        chat["chat input + history"]
        cards["answer, weather card, news cards, trace"]
    end

    subgraph ORCH["LangGraph orchestrator - agents/orchestrator.py"]
        router["router<br/>intent + city, day, topic<br/>LLM JSON or keyword rules"]
        weather["weather_agent"]
        news["news_agent"]
        responder["responder<br/>final answer<br/>LLM or template"]
        router -- "weather" --> weather
        router -- "news" --> news
        router -- "chat / missing city" --> responder
        weather --> responder
        news --> responder
    end

    client["MCP client - agents/mcp_client.py<br/>stdio, timeout, retry, cache"]

    subgraph SERVERS["MCP servers - mcp_servers/"]
        ws["weather_server.py<br/>geocode_location, get_weather"]
        ns["news_server.py<br/>get_top_headlines, search_news"]
    end

    om["Open-Meteo API<br/>fallback: wttr.in"]
    feeds["BBC RSS, Bing News RSS<br/>Hacker News API"]
    llm["Ollama<br/>qwen2.5-coder:7b"]

    chat --> router
    responder --> cards
    weather --> client
    news --> client
    client -- "stdio" --> ws
    client -- "stdio" --> ns
    ws --> om
    ns --> feeds
    router -.-> llm
    responder -.-> llm
```

### Components

| File | Role |
|---|---|
| `app.py` | Chat UI. Sends the question, history and memory to the orchestrator, shows each step live, then renders the answer and the cards |
| `agents/orchestrator.py` | Builds the LangGraph `StateGraph`, decides which nodes run (conditional edges), runs both workers in parallel when needed |
| `agents/router.py` | Turns the question into a plan: `intents`, `location`, `when`, `news_topic`, `news_category`. Uses the LLM in JSON mode; falls back to regex/keyword rules |
| `agents/workers.py` | `weather_agent` and `news_agent`. Each calls one MCP tool and turns failures into short messages for the user |
| `agents/mcp_client.py` | Reads `mcp_config/servers.json`, starts a server process over stdio for each call, applies timeout and retry, caches results |
| `mcp_servers/weather_server.py` | MCP server over the Open-Meteo geocoding and forecast APIs, with wttr.in as a fallback |
| `mcp_servers/news_server.py` | MCP server over BBC RSS, Bing News RSS and the Hacker News API, each a fallback for the previous one |

### How one request flows

Example: *"What's the weather in Tokyo and the latest tech news?"*

1. `app.py` passes the question, the last messages and the session memory to the graph.
2. **router** asks the LLM for a JSON plan and gets
   `{"intents": ["weather", "news"], "location": "Tokyo", "when": "now", "news_category": "technology"}`.
3. The conditional edge sees two intents, so **weather_agent** and **news_agent** start in parallel.
4. weather_agent calls `get_weather("Tokyo", 3)` and news_agent calls
   `get_top_headlines("technology", 5)`. Each call goes through the MCP client, which checks the
   cache first and otherwise starts the server over stdio.
5. **responder** waits for both results, gets them as JSON, and asks the LLM for a short answer.
   If a service failed, its error message goes into the same prompt, so the answer says which part is missing.
6. The UI streams the answer and shows the weather card, the news cards and the step trace.

### Shared state

All nodes read and write one state object (`AgentState`):

| Key | Written by | Content |
|---|---|---|
| `question`, `history` | app | current message and previous turns |
| `memory` | router | last location, last topic, last intents (for follow-ups) |
| `plan` | router | intents and parameters |
| `weather` / `weather_error` | weather_agent | tool result or error text |
| `news` / `news_error` | news_agent | tool result or error text |
| `answer` | responder | final text |
| `trace` | every node | list of steps shown in the UI (merged from parallel branches) |

### Conversation memory

After each turn the router stores the last location, day, topic and intents. On the next
question the router gets this memory together with the chat history, so:

- *"Will it snow tomorrow?"* keeps the city and changes the day.
- *"What about Paris?"* keeps the intent and changes the city.
- If weather is asked without any known city, the router stops and the responder asks for one.

### MCP tools

| Server | Tool | Returns |
|---|---|---|
| weather | `geocode_location(name)` | name, country, coordinates, timezone |
| weather | `get_weather(location, forecast_days=3)` | current conditions and a daily forecast (temperature, rain/snow chance, wind, sunrise/sunset) |
| news | `get_top_headlines(category="general", limit=5)` | latest headlines for a category |
| news | `search_news(query, limit=5)` | recent articles about a topic |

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
