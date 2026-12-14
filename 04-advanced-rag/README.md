# Kazakhstan Banking Law RAG: Advanced

▶️ [Click here to watch the demo video](https://teams.microsoft.com/l/meetingrecap?driveId=b%21roPdbhOkRE6zo9yY-Z8az1YBwPlcEFlOt2V3V3W3Yh3H_YHMJw_aQ74-hzt8j1Yd&driveItemId=01JJ2IAIFRHYOF266JAFB2AHC6AMAEKYFO&sitePath=https%3A%2F%2Fastanait-my.sharepoint.com%2F%3Av%3A%2Fg%2Fpersonal%2F255238_astanait_edu_kz%2FIQCxPhxde8kBQ6AcXgMARWCuAcizrSmk2ycuVvlFfpE9-Jo&fileUrl=https%3A%2F%2Fastanait-my.sharepoint.com%2Fpersonal%2F255238_astanait_edu_kz%2FDocuments%2F%D0%97%D0%B0%D0%BF%D0%B8%D1%81%D0%B8%2FMeeting+with+Zhaidar+Kairat-20261214_215200-Meeting+Recording.mp4%3Fweb%3D1&threadId=19%3Ameeting_NjE5MGI4OWQtZmM2ZC00MmViLWE2MWYtZjFhNDM0M2NlNGE1%40thread.v2&organizerId=d7ed1574-9cba-4c33-9b96-3f942c53aa21&tenantId=158f15f3-83e0-4906-824c-69bdc50d9d61&callId=8f24d7ab-dc0e-4652-8d35-3e12bd861d29&threadType=Meeting&meetingType=MeetNow&subType=RecapSharingLink_RecapCore&recapType=RecordingAndTranscript)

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

▶️ [Click here to watch the demo video](https://teams.microsoft.com/l/meetingrecap?driveId=b%21roPdbhOkRE6zo9yY-Z8az1YBwPlcEFlOt2V3V3W3Yh3H_YHMJw_aQ74-hzt8j1Yd&driveItemId=01JJ2IAIFRHYOF266JAFB2AHC6AMAEKYFO&sitePath=https%3A%2F%2Fastanait-my.sharepoint.com%2F%3Av%3A%2Fg%2Fpersonal%2F255238_astanait_edu_kz%2FIQCxPhxde8kBQ6AcXgMARWCuAcizrSmk2ycuVvlFfpE9-Jo&fileUrl=https%3A%2F%2Fastanait-my.sharepoint.com%2Fpersonal%2F255238_astanait_edu_kz%2FDocuments%2F%D0%97%D0%B0%D0%BF%D0%B8%D1%81%D0%B8%2FMeeting+with+Zhaidar+Kairat-20261214_215200-Meeting+Recording.mp4%3Fweb%3D1&threadId=19%3Ameeting_NjE5MGI4OWQtZmM2ZC00MmViLWE2MWYtZjFhNDM0M2NlNGE1%40thread.v2&organizerId=d7ed1574-9cba-4c33-9b96-3f942c53aa21&tenantId=158f15f3-83e0-4906-824c-69bdc50d9d61&callId=8f24d7ab-dc0e-4652-8d35-3e12bd861d29&threadType=Meeting&meetingType=MeetNow&subType=RecapSharingLink_RecapCore&recapType=RecordingAndTranscript)
