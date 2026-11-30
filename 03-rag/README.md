# Kazakhstan Banking Law RAG

## Overview

A RAG assistant that answers questions about eight Kazakhstan banking laws (banks, National Bank, deposit guarantee, currency control, financial supervision, credit bureaus, payments, bankruptcy). A question is embedded with bge-m3, the closest law articles are found in PostgreSQL + pgvector, and an LLM answers from those articles only, with `[n]` citations. Details are in [PROJECT.md](PROJECT.md).

## Installation

```bash
cp .env.example .env
uv sync
docker-compose -f deploy/docker-compose.yml up -d db
docker-compose -f deploy/docker-compose.yml --profile llm up -d llm   # local Qwen via vLLM, or point .env at DIAL
uv run python scripts/ingest.py
```

## Usage

```bash
uv run streamlit run src/lawrag/ui.py                       # web UI on http://localhost:8501
uv run python scripts/ask.py "Какая сумма депозита гарантируется?"
uv run python scripts/ask.py --no-rag "Какая сумма депозита гарантируется?"
uv run python scripts/search.py "Что такое кредитное бюро?"  # vector search only
uv run python scripts/eval_retrieval.py
```

## Performance

| | Result |
|---|---|
| Dataset | 8 laws, 646 articles, 2.1 M characters → 2,583 chunks |
| Ingest (bge-m3 on one H200) | 28 s |
| Retrieval, 15 labelled questions | hit@1 9/15, hit@5 14/15, MRR@5 0.750 |
| Answer time (Qwen3.8-27B, thinking off) | ~15 s |

## Demo

Video: see the link in [PROJECT.md](PROJECT.md#demo-video).
