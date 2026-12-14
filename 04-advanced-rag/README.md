# Kazakhstan Banking Law RAG: Advanced

## Overview

Evaluation-driven improvement of the [Module 3 RAG system](../03-rag/PROJECT.md):
- an automated test bench (145 labelled questions, several operational conditions, bootstrap significance tests);
- three enhancement iterations: contextual chunk annotation, BM25 hybrid search, and cross-encoder re-ranking.

The full process and results are in [REPORT.md](REPORT.md).

## Installation

```bash
cp .env.example .env
uv sync
docker-compose -f deploy/docker-compose.yml up -d db
docker exec user7-lawrag-db psql -U rag -d rag -c "CREATE DATABASE rag_adv"
docker-compose -f deploy/docker-compose.yml --profile llm up -d llm
uv run python scripts/ingest.py
```

## Usage

```bash
uv run streamlit run src/lawrag/ui.py                        # chat UI with the improved retriever
uv run python scripts/ask.py "Что сказано в статье 30 закона о Нацбанке?"
uv run python scripts/eval_retrieval.py hybrid3_rerank --split test
uv run python scripts/compare.py baseline hybrid3_rerank
uv run python scripts/eval_answers.py hybrid3_rerank --split test --runs 3
```

Set `RETRIEVER=baseline` in `.env` to run the original Module 3 retrieval.

## Performance

| Test split (84 questions) | Baseline | Improved | Change (95 % CI) |
|---|---|---|---|
| Hit@1 (primary) | 0.500 | **0.810** | **+61.9 %** [+32.7 %, +105.7 %] |
| MRR@5 | 0.606 | 0.859 | +41.7 % [+24.3 %, +65.3 %] |
| Citation-style queries, Hit@1 | 0.24 | 0.76 | |
| Answer correctness (LLM judge, 3 runs) | 0.488 | 0.667 | +36.7 % |
| End-to-end latency p95 | 14.5 s | 17.4 s | +20 % |

## Demo

Video: link will be added here.
