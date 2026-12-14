# Advanced RAG: evaluation-driven improvement of the Kazakhstan Banking Law RAG

This report covers the whole Module 4 process: the kick-off (metric choice and research setup), the baseline measurement, each enhancement, and the re-measurements. Sections are appended in the order the work was done.

| Assignment requirement | Where in this report |
|---|---|
| Define metrics valuable for the system and the RAG subsystem | [1.2 Metric catalogue](#12-metric-catalogue) |
| Select one or two of the most valuable metrics | [1.3 Selected metrics](#13-selected-metrics) |
| Kick-off report with the research setup | [Part 1](#part-1-kick-off) |
| Automated testing environment over a range of operational conditions | [1.5 Evaluation setup](#15-evaluation-setup), Part 2 |
| Updated report on the current system state | Part 2: baseline |
| Enhancement choice, rationale and approach | [1.6 Enhancement candidates](#16-enhancement-candidates), Part 3 |
| Re-applied measurements, appended report | Part 3 and later |
| Iterations and milestone conclusions | Parts 3+ and Conclusions |
| ≥ 30 % increase of a valuable metric, above normal fluctuations | [1.4 Success criterion](#14-success-criterion), Conclusions |

---

## Part 1. Kick-off

### 1.1 System under test

The system is the Module 3 RAG assistant ([`03-rag`](../03-rag/PROJECT.md)):
- **Corpus:** 8 Kazakhstan banking laws, 646 articles, split into 2,583 chunks by article, about 1,200 characters each.
- **Retrieval:** `BAAI/bge-m3` embeddings (1024-d) with cosine top-k search in PostgreSQL + pgvector. Top-5 chunks go to the LLM.
- **Generation:** Qwen3.8-27B (vLLM) answers only from the numbered chunks and cites them as `[n]`.

The improved system is built in this folder, `04-advanced-rag`, so the Module 3 submission stays unchanged.

**Who uses it and what they need:**

| User | Typical query | What makes the answer valuable |
|---|---|---|
| Compliance officer, lawyer, bank analyst (primary users) | «ст. 70 закона о банках», «требования ст. 15-1 закона о платежах», questions in legal terminology | The exact article, first. A wrong or neighbouring article means a wrong legal conclusion. |
| Bank client, student (secondary users) | «если банк закроют, сколько вернут с вклада?» | The right article in plain language, and an honest "not covered" when the laws don't cover it |

### 1.2 Metric catalogue

| Layer | Metric | Definition | Value to business / user |
|---|---|---|---|
| Retrieval | **Hit@1** (top-1 article accuracy) | Share of questions where the first retrieved chunk belongs to a gold article (law + article) | The first source is what the LLM relies on most and what the user sees as `[1]`. For article lookups it *is* the answer. |
| Retrieval | **MRR@5** | Mean of 1/rank of the first gold chunk in the top 5, 0 if absent | Rewards putting the right article high, not just somewhere in the context |
| Retrieval | Hit@5 (context recall) | Gold article anywhere in the 5 chunks sent to the LLM | Upper bound for answer correctness: no gold chunk means no correct grounded answer |
| Retrieval | Law accuracy@1 | First chunk is from the right law | Diagnoses cross-law confusion (e.g. deposit question answered from the payments law) |
| Generation | Answer correctness | LLM judge compares the answer with the gold article's key facts: correct / partial / wrong | End-user value of the whole pipeline |
| Generation | Citation faithfulness | Share of `[n]` citations whose chunk actually supports the sentence (LLM judge) | Trust: the lecture's "avoid hallucinations and trust the output" challenge |
| Generation | Out-of-scope refusal rate | Share of off-topic questions answered with "not covered" instead of an invented answer | Prevents confident wrong answers |
| Operations | Latency p50 / p95 per query | Wall-clock time of retrieval and of the full answer | User experience, and the cost of extra steps such as re-ranking |

### 1.3 Selected metrics

- **Primary: Hit@1 (top-1 article accuracy).**
- **Secondary: MRR@5.**

**Why these two:**
1. **The failures are in ranking, not in recall.** A pilot run (below) shows that the right article is usually somewhere in the results, but often not first. For citation-style queries it's frequently not in the top 10 at all.
2. **The first source matters most.** The LLM leans on the first source, and the lecture's needle-in-a-haystack and WikiQA evidence shows that models lose or ignore information that isn't prominent. When chunks from a wrong law come first, the answer comes from the wrong law.
3. **For the primary users the top hit *is* the product.** When a compliance officer types «ст. 70 закона о банках», anything other than Article 70 of the banking law first is a failure.
4. **Hit@5 alone wouldn't show the problem.** On plain-language questions it's already about 0.95, so it is tracked as a guardrail instead.

**Guardrails** (an enhancement must not make these worse): Hit@5, answer correctness, out-of-scope refusal rate, and latency p95 at no more than 2× the baseline.

**Pilot probe** (current system, 23 hand-written questions with hand-checked gold articles):

| Query style | Example | Hit@1 | Not in top 10 |
|---|---|---|---|
| Plain language, RU + EN (12) | «Перевела деньги не тому человеку, можно ли их вернуть?» | 11/12 | 0 |
| Article reference (8) | «Статья 9 закона 167-VI», «ст. 70 закона о банках» | **3/8** | **2/8** |
| Detail inside a long article (2) | «Сколько лет кредитное бюро хранит кредитную историю?» | 2/2 | 0 |
| Needs two laws (1) | «Что будет с депозитом, если у банка отзовут лицензию?» | 0/1 | 1/1 |

**Root cause found in the data:**
- A chunk starts with «Статья 9. …» but contains **neither the law's title nor its number**. A query naming the law has nothing to match on.
- Dense embeddings are weak on exact tokens such as article numbers («9», «15-1», «100») and law numbers («167-VI»).

This matches the lecture's warning that similarity search alone is insufficient.

### 1.4 Success criterion

- **Target:** Hit@1 on the held-out **test** split improves by **at least 30 % relative to the baseline**: Hit@1_new ≥ 1.3 × Hit@1_baseline.
- **Above normal fluctuations:**
  - **Retrieval** with a fixed index is deterministic, so repeated runs give identical numbers. Fluctuation therefore comes from *which questions are sampled*. It is estimated by a **paired bootstrap** over test questions (10,000 resamples). The gain counts only if the 95 % confidence interval of the relative improvement lies above +30 %, and McNemar's test on per-question Hit@1 gives p < 0.05.
  - **LLM-dependent steps** (query rewriting, answer generation, LLM judge) are non-deterministic. Each such configuration is run **3 times**, as the lecture recommends 3–5 bulk runs, and the run-to-run spread is reported next to the mean.
- **No tuning on test:** any parameter choice (k, fusion weights, reranker depth) is made on the **dev** split only.

### 1.5 Evaluation setup

**Evaluation dataset** (`04-advanced-rag/data/eval_set.csv`, built in Part 2):

| Group | Count | How it is created |
|---|---|---|
| Plain-language questions (RU) | 40 | An LLM writes a layperson question for a stratified sample of articles (all 8 laws), with an instruction not to reuse the article's key terms |
| Professional / legal-terminology questions (RU) | 30 | Same, but in professional wording |
| Citation-style references | 30 | Generated from templates with real variants of how laws are cited: full title, short name («закон о банках»), number («167-VI»), «ст.» / «статья», with or without a question |
| English questions (cross-lingual) | 10 | An LLM writes English questions for Russian articles |
| Multi-law questions | 10 | Written by hand. Several gold articles are accepted. |
| Out-of-scope questions | 10 | Generation metrics only (refusal rate) |

- **Annotation:** each question has `query_type`, `law_id`, gold `article` (one or more accepted), and for generation a one-line `key_fact`.
- **Quality control:** every generated item is checked by the author before it enters the set: the question must be answerable from the gold article, and it must not copy the article's wording. Items that fail are rewritten or dropped. The 15 hand-labelled questions from Module 3 are kept as an extra sanity subset.
- **Split:** 30 % **dev** (for tuning), 70 % **test** (all reported numbers), stratified by query type.
- **Lecture's advice and our limits:** ideally the eval set is built with subject-matter experts. We have none, so the set is LLM-assisted and author-checked. This is listed as a threat to validity.

**Operational conditions measured:**

| Condition | Values |
|---|---|
| Query type | plain language, professional, citation-style, English, multi-law |
| Context size k | 1, 3, 5, 10 |
| Query noise | clean vs. typo-perturbed copy of each question (random character swaps or deletions in about 10 % of words, fixed seed) |
| Repetitions | ×3 for every configuration with an LLM step |

**Automated scripts** (Part 2):
- `scripts/eval_retrieval.py` runs every condition and writes per-question rows to `results/<config>.csv` and the summary metrics to `results/<config>.json`.
- `scripts/compare.py` runs the paired bootstrap and McNemar test between two configs and prints the markdown table that is appended to this report.
- `scripts/eval_answers.py` measures the generation guardrails: answer correctness, citation faithfulness, refusal rate, and latency.

**Reproducibility** (the lecture's version-control advice): every result file records the git commit, the embedding model, the reranker (if any), the LLM name, the prompt version, k, and the chunking settings.

### 1.6 Enhancement candidates

Ordered by how directly they attack the root cause. Each is applied, measured and kept or dropped based on dev results, one step at a time:

| # | Enhancement (lecture lever) | Hypothesis |
|---|---|---|
| 1 | **Contextual chunk annotation:** prefix every chunk with law title, number and article heading before embedding (better chunking / annotation) | Queries that name the law or article become matchable at all |
| 2 | **Hybrid search:** BM25 (PostgreSQL full-text, Russian stemming) + vector, fused with Reciprocal Rank Fusion | Exact tokens such as «15-1», «167-VI» and legal terms are matched literally, which dense vectors miss |
| 3 | **Re-ranking:** cross-encoder `BAAI/bge-reranker-v2-m3` over the fused top 30 | Better ordering inside the candidates, which raises Hit@1 directly |
| 4 | **Query router + metadata filtering:** detect «ст. N закона X» and look the article up by metadata | Citation-style queries become exact lookups |
| 5 | **HyDE / step-back rewriting** for plain-language and noisy queries (only if dev shows they're the remaining errors) | Bridges vocabulary mismatch between everyday words and legal text |

Graph RAG is out of scope for now. Only the small multi-law group would benefit, and it's revisited if multi-law questions remain the main error after these steps.

**Error analysis after every iteration** (following the lecture): each miss is classified as *poor similarity* (gold chunk ranked low), *missing chunk* (gold text split badly or absent), or *too many similar chunks* (neighbouring articles of the same law crowd it out). The next enhancement is chosen from the dominant class.

### 1.7 Threats to validity

- **LLM-assisted questions** may be easier or harder than real user queries. This is mitigated by author review, mixed query types, and the hand-written pilot and Module 3 subsets.
- **Small test set** (~85 questions). This is mitigated by bootstrap confidence intervals instead of single numbers.
- **Over-fitting the enhancements to the eval set.** This is mitigated by the dev/test split: test is run only once per finished configuration.
- **The citation-style query share is an assumption** about the primary users, not measured traffic. Results are therefore reported per query type as well as overall.

---

## Part 2. Testing environment and baseline

### 2.1 What was built

| File | Purpose |
|---|---|
| `scripts/build_eval_set.py` | Builds `data/eval_set.csv` from the laws, as described in 1.5 (seed 42) |
| `data/eval_handwritten.csv` | Hand-written multi-law questions (with verified gold articles) and out-of-scope questions |
| `src/lawrag/retrieval.py` | Registry of retrieval configurations; `baseline` = Module 3 vector search |
| `scripts/eval_retrieval.py` | Runs a configuration over a split under clean and typo conditions, at depth 10, and writes `results/<config>_<split>.csv` (per question) and `.json` (metrics per query type with run metadata) |
| `scripts/eval_answers.py` | Full RAG pipeline ×3 runs with an LLM judge: answer correctness, citation faithfulness, out-of-scope refusal, end-to-end latency |
| `scripts/compare.py` | Paired bootstrap (10,000 resamples) and McNemar test between two configurations |

**How to run:**

```bash
uv run python scripts/build_eval_set.py              # once
uv run python scripts/eval_retrieval.py baseline --split test
uv run python scripts/eval_answers.py baseline --split test --runs 3
uv run python scripts/compare.py baseline <new_config>
```

The baseline index is a fresh copy of the Module 3 index (database `rag_adv`, 2,583 chunks, same chunking and embeddings).

### 2.2 Evaluation dataset

145 questions. QC means: (a) the question must not copy the article title, and (b) an LLM answerability check must confirm the article answers it.

| Query type | Total | dev | test | Source | Passed automatic QC |
|---|---|---|---|---|---|
| plain | 40 | 12 | 28 | LLM-generated | 48/56 candidates |
| professional | 30 | 9 | 21 | LLM-generated | 33/42 |
| english | 10 | 3 | 7 | LLM-generated | 14/14 |
| citation | 30 | 9 | 21 | templates over real citation forms | – |
| multi_law | 10 | 3 | 7 | hand-written, 2–4 accepted gold articles | – |
| out_of_scope | 10 | 3 | 7 | hand-written (answer metrics only) | – |
| module3 (sanity) | 15 | – | 15 | Module 3 hand-labelled set, reported separately | – |

- **Retrieval metrics** use the 84 test questions. Out-of-scope questions are excluded, and the `module3` sanity group is reported separately rather than counted in "overall".
- **The 23 pilot questions** from 1.3 are not in the set, because they were used to choose the metric.
- **Author review** of every generated item (1.5) is listed as an open task below.

### 2.3 Baseline: retrieval (test split, n = 84)

**Clean queries:**

| group | n | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@5 | Law@1 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| **overall** | 84 | **0.500** | 0.714 | 0.786 | 0.821 | **0.606** | 0.786 | 54 | 74 |
| citation | 21 | 0.238 | 0.333 | 0.429 | 0.429 | 0.307 | 0.571 | 50 | 67 |
| english | 7 | 0.571 | 0.714 | 0.857 | 1.000 | 0.679 | 0.857 | 57 | 68 |
| multi_law | 7 | 0.286 | 0.857 | 1.000 | 1.000 | 0.536 | 1.000 | 52 | 62 |
| plain | 28 | 0.536 | 0.857 | 0.893 | 0.929 | 0.676 | 0.821 | 55 | 75 |
| professional | 21 | 0.762 | 0.857 | 0.905 | 0.952 | 0.811 | 0.857 | 54 | 75 |
| *module3 (sanity)* | 15 | 0.600 | 0.867 | 0.933 | 0.933 | 0.750 | 0.867 | 51 | 75 |

**Queries with typos (~10 % of words perturbed):**

| group | n | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@5 | Law@1 |
|---|---|---|---|---|---|---|---|
| **overall** | 84 | **0.488** | 0.714 | 0.750 | 0.821 | **0.594** | 0.786 |
| citation | 21 | 0.238 | 0.381 | 0.429 | 0.476 | 0.321 | 0.571 |
| plain | 28 | 0.500 | 0.821 | 0.857 | 0.893 | 0.646 | 0.821 |
| professional | 21 | 0.762 | 0.857 | 0.857 | 0.952 | 0.810 | 0.857 |

**What the baseline shows:**
1. **Only half of the questions get the right article first** (Hit@1 = 0.50). Yet the right article is in the top 10 for 82 % of them. The problem is ordering, which is what Hit@1 and MRR measure.
2. **Citation-style queries are the weakest group:** Hit@1 = 0.24, and the right *law* is first only 57 % of the time. Without the law's name in the chunks, «статья 30 закона о Нацбанке» matches Article 30 of any law.
3. **Context size k** (operational condition): going from k = 1 to k = 5 raises the chance that the gold article reaches the LLM from 0.50 to 0.79. A larger k hides ranking errors but costs prompt tokens and adds distractors.
4. **Typos** cost only about 1 point of Hit@1, because bge-m3 is robust to small spelling noise. Query noise is therefore *not* the main problem, and HyDE or typo correction are deprioritised.
5. **Sampling fluctuation is large.** On the small dev split (n = 36) the same system scores Hit@1 = 0.78, against 0.50 on test. Single numbers on ~40–80 questions are unreliable, which confirms the decision to judge improvements by paired bootstrap confidence intervals and not by point values.

### 2.4 Baseline: generated answers (test split, 3 runs)

| metric | mean of 3 runs | spread (max − min) |
|---|---|---|
| answer correct (LLM judge) | 0.488 | 0.071 |
| correct or partial | 0.694 | 0.071 |
| citation faithfulness | 0.941 | 0.010 |
| out-of-scope refusal rate | 1.000 | 0.000 |
| latency p50 / p95 (s) | 5.16 / 14.49 | 0.11 / 1.13 |

- **Run-to-run spread:** answer correctness moves by **±7 points** between identical runs. Any generation-level claim therefore needs the 3-run mean.
- **Correctness follows retrieval:** correctness (0.49) is close to retrieval Hit@1 (0.50). When the first source is wrong, the answer usually is too, which supports choosing Hit@1 as the primary metric.
- **Already healthy:** citation faithfulness and refusal are already high. They remain guardrails.

### 2.5 Error analysis (dev split, baseline)

The test split is not inspected question by question, to avoid tuning to it. The 8 dev questions that miss rank 1:

| Error class | Count | Examples |
|---|---|---|
| Wrong law ranked first ("too many similar chunks" from another law) | 4 | «ст. 30 закона о Нацбанке» → Article 30 of the *banks* law. «Кому платят деньги, если у банка отозвали лицензию?» → banks law Art. 48-1 instead of the deposit-guarantee law. |
| Right law, wrong article ("poor similarity" of the gold chunk) | 3 | Gold at rank 2, 3, 6 inside the correct law |
| Multi-law question, no gold in top 10 | 1 | Bank bankruptcy and deposit payout |

**Diagnosis:** chunks carry the article heading but **not the law's title or number**. For an embedding model, two «Статья 30» chunks from different laws differ only in their body text, and the query's law reference has nothing to match.

### 2.6 Milestone 1: conclusions

- **Baseline (test):** Hit@1 = 0.500 and MRR@5 = 0.606.
- **Target:** Hit@1 ≥ 0.650, with the bootstrap 95 % CI of the relative gain above +30 %.
- **Next step:** enhancement #1 from 1.6, contextual chunk annotation, because the dominant error class is wrong-law confusion. Hybrid BM25 is next, for the exact-token (article number) part of citation queries.
- **Open task:** the author's manual review of the generated questions in `data/eval_set.csv` (column `question` against `golds`). Items found wrong will be fixed and the baseline re-run before Part 3 numbers are final.
