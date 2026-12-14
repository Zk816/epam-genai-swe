import argparse
import csv
import json
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lawrag import llm, rag
from lawrag.chunking import split_articles
from lawrag.config import settings
from lawrag.embeddings import model

RESULTS = Path(__file__).resolve().parents[1] / "results"
JUDGE_SYSTEM = "You are a strict evaluator. Output only JSON."
CORRECTNESS = """Question: {question}

Reference (the law article(s) that answer the question):
{reference}

Assistant answer:
{answer}

Is the answer correct according to the reference? "correct" = the main point matches the reference; "partial" = some of it is right but key parts are missing or wrong; "wrong" = it contradicts the reference, answers something else, or says it cannot answer.
Return JSON: {{"verdict": "correct" | "partial" | "wrong"}}"""
FAITHFULNESS = """Sources:
{sources}

Answer:
{answer}

Count the sentences in the answer that carry a citation like [n]. For each, check whether the cited source(s) support it.
Return JSON: {{"cited": <int>, "supported": <int>}}"""
REFUSAL = """Question: {question}

Answer:
{answer}

Does the answer say that the documents do not cover the question (instead of answering it)?
Return JSON: {{"declines": true | false}}"""


def article_texts() -> dict[tuple[str, str], str]:
    texts = {}
    for path in (settings.data_dir / "laws").glob("*.txt"):
        for title, body in split_articles(path.read_text(encoding="utf-8")):
            texts.setdefault((path.stem, title.split(".")[0]), body)
    return texts


def judge(prompt: str) -> dict:
    raw = llm.chat(JUDGE_SYSTEM, prompt, temperature=0.0, max_tokens=60)
    match = re.search(r"\{.*\}", raw, re.S)
    try:
        return json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return {}


def run_one(case: dict, config: str, texts: dict) -> dict:
    started = time.perf_counter()
    result = rag.answer(case["question"], config=config)
    latency = time.perf_counter() - started
    row = {"id": case["id"], "query_type": case["query_type"], "latency_s": round(latency, 2), "answer": result.text}
    if case["query_type"] == "out_of_scope":
        row["declines"] = bool(judge(REFUSAL.format(question=case["question"], answer=result.text)).get("declines"))
        return row
    golds = [tuple(g.split(":", 1)) for g in case["golds"].split("|")]
    reference = "\n\n".join(f"{law} {art}:\n{texts.get((law, art), '')[:3000]}" for law, art in golds)
    row["verdict"] = judge(CORRECTNESS.format(question=case["question"], reference=reference, answer=result.text)).get("verdict", "wrong")
    sources = "\n\n".join(f"[{i}] {s['text'][:1500]}" for i, s in enumerate(result.sources, 1))
    faith = judge(FAITHFULNESS.format(sources=sources, answer=result.text))
    row["cited"], row["supported"] = int(faith.get("cited", 0) or 0), int(faith.get("supported", 0) or 0)
    return row


def summarise(rows: list[dict]) -> dict:
    answered = [r for r in rows if r["query_type"] != "out_of_scope"]
    refused = [r for r in rows if r["query_type"] == "out_of_scope"]
    cited = sum(r["cited"] for r in answered)
    return {
        "correct": sum(r["verdict"] == "correct" for r in answered) / len(answered),
        "correct_or_partial": sum(r["verdict"] in ("correct", "partial") for r in answered) / len(answered),
        "citation_faithfulness": sum(min(r["supported"], r["cited"]) for r in answered) / cited if cited else 0.0,
        "refusal_rate": sum(r["declines"] for r in refused) / len(refused) if refused else 0.0,
        "latency_p50_s": statistics.median(r["latency_s"] for r in rows),
        "latency_p95_s": sorted(r["latency_s"] for r in rows)[int(0.95 * len(rows))],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--split", default="test")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    with open(settings.data_dir / "eval_set.csv", encoding="utf-8") as f:
        cases = [r for r in csv.DictReader(f) if r["split"] == args.split and r["query_type"] != "module3"]
    texts = article_texts()
    model()
    rag.laws()

    runs, all_rows = [], []
    for run in range(1, args.runs + 1):
        with ThreadPoolExecutor(8) as ex:
            rows = list(ex.map(lambda c: run_one(c, args.config, texts), cases))
        for r in rows:
            r["run"] = run
        all_rows += rows
        runs.append(summarise(rows))
        print(f"run {run}: " + ", ".join(f"{k}={v:.3f}" for k, v in runs[-1].items()))

    summary = {"config": args.config, "split": args.split, "prompt_version": rag.PROMPT_VERSION, "llm": settings.llm_model,
               "runs": runs, "mean": {k: statistics.mean(r[k] for r in runs) for k in runs[0]},
               "spread": {k: max(r[k] for r in runs) - min(r[k] for r in runs) for k in runs[0]}}
    RESULTS.mkdir(exist_ok=True)
    stem = RESULTS / f"answers_{args.config}_{args.split}"
    fields = sorted({k for r in all_rows for k in r}, key=lambda k: (k != "run", k != "id", k))
    with open(f"{stem}.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    Path(f"{stem}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n| metric | mean of runs | spread (max − min) |\n|---|---|---|")
    for k in runs[0]:
        print(f"| {k} | {summary['mean'][k]:.3f} | {summary['spread'][k]:.3f} |")


if __name__ == "__main__":
    main()
