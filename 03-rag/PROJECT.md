# Kazakhstan Banking Law RAG — project description

▶️ [Click here to watch the demo video](https://astanait-my.sharepoint.com/:v:/r/personal/255238_astanait_edu_kz/_layouts/15/stream.aspx?id=%2Fpersonal%2F255238_astanait_edu_kz%2FDocuments%2F%D0%97%D0%B0%D0%BF%D0%B8%D1%81%D0%B8%2FMeeting%20with%20Zhaidar%20Kairat-20261130_193431-Meeting%20Recording.mp4&nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJTdHJlYW1XZWJBcHAiLCJyZWZlcnJhbFZpZXciOiJTaGFyZURpYWxvZy1MaW5rIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXcifX0%3D&share=cQrXsKMvcYrUQK2jkMp64DJ8EgUCYdoJl_yjV1N3Gyn3mWMn_A)

## Main idea

People working with banks in Kazakhstan (analysts, compliance staff, students, depositors) often need a quick answer such as *"How much of my deposit is guaranteed?"* or *"Can a credit bureau issue my report without my consent?"*. The answers are in long laws on adilet.zan.kz, hundreds of articles each. General LLMs answer such questions from memory and often answer for the wrong country: asked about guaranteed deposits, the base model replied with Russia's 1.4 M roubles.

This tool answers from the actual law text. It finds the relevant articles, gives them to the LLM together with the question, and returns an answer that cites the law, article and link for every claim.

## Concepts

- **RAG (retrieval-augmented generation):** the LLM gets the user question plus the most relevant documents in one prompt, so it answers from them instead of from memory.
- **Chunking:** laws are split by article (`Статья N.`), the natural unit of legal meaning. Long articles are split further into ~1,200-character windows with 200 characters of overlap; every piece keeps its article heading.
- **Embeddings:** each chunk becomes a 1,024-dimensional vector from `BAAI/bge-m3`, a multilingual model that works well for Russian. Vectors are L2-normalised, so cosine similarity measures closeness in meaning.
- **Vector search:** the question is embedded the same way, and PostgreSQL + pgvector returns the k nearest chunks by cosine distance, using an HNSW index.
- **Grounded generation:** the system prompt tells the LLM to use only the numbered sources, cite them as `[n]`, mention when a law is repealed, and say so when the sources don't contain the answer.

## Design

```
                     ingest (once)                                   question (every request)
data/laws/*.txt ─► chunk by article ─► bge-m3 ─► pgvector     Streamlit UI ─► bge-m3 ─► pgvector top-k
data/manifest.csv ─────────── law metadata ───► laws table                         │
                                                                                     ▼
                                              answer + sources ◄── LLM ◄── prompt: rules + [1..k] chunks + question
```

| Step | File |
|---|---|
| Source data preparation | `scripts/prepare_data.py` → `data/laws/*.txt`, annotations in `data/manifest.csv` |
| Database with vector search | `deploy/docker-compose.yml` (pgvector/pgvector:pg16), `src/lawrag/schema.sql`, `src/lawrag/db.py` |
| Embeddings client | `src/lawrag/embeddings.py` |
| Chunking | `src/lawrag/chunking.py` |
| Loading the database | `scripts/ingest.py` |
| LLM client | `src/lawrag/llm.py` (local vLLM or EPAM DIAL) |
| RAG pipeline | `src/lawrag/rag.py` |
| UI | `src/lawrag/ui.py` (Streamlit), `scripts/ask.py` (CLI) |
| Quality check | `scripts/eval_retrieval.py`, `data/eval_questions.csv` |

## Dataset

Eight current Russian-language texts of Kazakhstan laws, saved from the official legal database [adilet.zan.kz](https://adilet.zan.kz) on 2026-09-30:

| id | Law | No. | Adopted | Status |
|---|---|---|---|---|
| national_bank | О Национальном Банке Республики Казахстан | 2155 | 1995-03-30 | in force |
| banks | О банках и банковской деятельности в Республике Казахстан | 2444 | 1995-08-31 | repealed 2026-01-16 by No. 258-VIII |
| deposit_guarantee | Об обязательном гарантировании депозитов | 169-III | 2006-07-07 | in force |
| currency | О валютном регулировании и валютном контроле | 167-VI | 2018-07-02 | in force |
| supervision | О государственном регулировании, контроле и надзоре финансового рынка | 474-II | 2003-07-04 | in force |
| credit_bureaus | О кредитных бюро и формировании кредитных историй | 573 | 2004-07-06 | in force |
| payments | О платежах и платежных системах | 11-VI | 2016-07-26 | in force |
| bankruptcy | О реабилитации и банкротстве | 176-V | 2014-03-07 | in force |

- **Representative:** together the laws cover the main legal questions of the banking sector: central bank, bank licensing and liquidation, deposit insurance, FX control, supervision and sanctions, credit histories, payments and e-money, insolvency.
- **Annotation:** `data/manifest.csv` holds, for each law, its id, official title, number, adoption date, legal status, topic and source URL. Every chunk in the database carries its law id and article reference (`Статья 18`), so each answer can be traced to an exact article.
- **Cleaning:** `prepare_data.py` strips the adilet page UI (menus, buttons, "НЦПС «Әділет»" footers) and rejoins lines that the HTML split mid-sentence. The result is 2.1 M characters and 646 articles.
- **Evaluation set:** `data/eval_questions.csv` has 15 paraphrased questions, each labelled with the law and article that answers it.

## Technical details

| Component | Choice |
|---|---|
| Language / packaging | Python 3.12, `uv` |
| Database | PostgreSQL 16 + pgvector in Docker, HNSW index on `vector(1024)`, cosine distance |
| Embeddings | `BAAI/bge-m3` via sentence-transformers, 1,024-d, normalised; runs on GPU or CPU |
| LLM | Qwen3.8-27B-FP8 served locally by vLLM (OpenAI-compatible API, thinking off). The client also supports EPAM DIAL (`LLM_PROVIDER=dial`) |
| UI | Streamlit chat with a top-k slider; every answer shows the retrieved chunks, their similarity and the adilet link |
| Config | `.env` (see `.env.example`) |

Database schema: `laws(id, title, number, adopted, status, topic, url)` and `chunks(id, law_id, ordinal, article, text, embedding vector(1024))`.

Measured results:
- ingest takes 28 s for 2,583 chunks;
- retrieval on the 15 labelled questions: hit@1 9/15, hit@5 14/15, MRR@5 0.750;
- an answer takes about 15 s.

## Requirements

- **Functional:**
  - answer questions in Russian or English about the eight laws;
  - cite law, article and link for every claim;
  - say explicitly when the documents do not contain the answer;
  - warn when a cited law is repealed.
- **Non-functional:**
  - runs fully locally: no data leaves the machine with the local LLM;
  - re-running ingest is idempotent: a law's chunks are replaced, not duplicated;
  - a new law is added with one row in `manifest.csv` plus its text.
- **Environment:**
  - Docker, Python 3.12 and `uv`;
  - about 3 GB of disk for bge-m3;
  - for the local LLM, a GPU with about 60 GB of memory. Otherwise use a DIAL / OpenAI key.

## Limitations

- **Small corpus:** the corpus has only eight laws. Bylaws (resolutions of the National Bank and ARDFM) are not included, and many exact numbers live there: for example, the minimum capital of a bank. The system correctly answers that the law doesn't state the amount.
- **Text is frozen:** law texts are a snapshot from 2026-09-30, and later amendments are not reflected. The banks law is included but marked as repealed. Its replacement, No. 258-VIII, is not in the dataset.
- **Vector-only search:** exact terms and article numbers ("статья 50") are matched by meaning, not literally, so one of the 15 test questions misses top-5. Hybrid search with BM25 and a reranker would fix this.
- **Russian only:** there is no Kazakh-language text.
- **No conversation memory:** every question is answered on its own.
- **Not legal advice:** answers are only as reliable as the retrieved chunks, and the LLM can still misread an article. The sources are always shown so the user can check.

## Demo video

▶️ [Click here to watch the demo video](https://astanait-my.sharepoint.com/:v:/r/personal/255238_astanait_edu_kz/_layouts/15/stream.aspx?id=%2Fpersonal%2F255238_astanait_edu_kz%2FDocuments%2F%D0%97%D0%B0%D0%BF%D0%B8%D1%81%D0%B8%2FMeeting%20with%20Zhaidar%20Kairat-20261130_193431-Meeting%20Recording.mp4&nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJTdHJlYW1XZWJBcHAiLCJyZWZlcnJhbFZpZXciOiJTaGFyZURpYWxvZy1MaW5rIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXcifX0%3D&share=cQrXsKMvcYrUQK2jkMp64DJ8EgUCYdoJl_yjV1N3Gyn3mWMn_A)
