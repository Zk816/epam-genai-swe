import csv
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lawrag import llm
from lawrag.chunking import split_articles
from lawrag.config import settings

SEED = 42
DATA = settings.data_dir
COUNTS = {"plain": 40, "professional": 30, "english": 10, "citation": 30}
OVERSAMPLE = 1.4

STYLE = {
    "plain": "an ordinary bank client with no legal background would ask, in Russian, using everyday words",
    "professional": "a compliance officer or lawyer would ask, in Russian, using professional legal terminology",
    "english": "a foreign analyst would ask, in English",
}

GENERATE = """Below is one article of a Kazakhstan law.

Article ({title}):
{body}

Write ONE question that {style}. The answer must be in this article.
Rules: do not mention the article number, the law's name or number; do not copy the article title; one sentence.
Also write key_fact: one short sentence in Russian, taken from the article, that answers the question.
Return only JSON: {{"question": "...", "key_fact": "..."}}"""

CHECK = """Article:
{body}

Question: {question}

Can this question be answered from this article alone? Reply with one word: yes or no."""

LAW_CITED_AS = {
    "national_bank": ["закона о Национальном Банке", "закона о Нацбанке", "Закона РК № 2155"],
    "banks": ["закона о банках", "закона о банках и банковской деятельности", "Закона РК № 2444"],
    "deposit_guarantee": ["закона о гарантировании депозитов", "закона об обязательном гарантировании депозитов", "закона № 169-III"],
    "currency": ["закона о валютном регулировании", "закона о валютном регулировании и валютном контроле", "закона 167-VI"],
    "supervision": ["закона о государственном регулировании финансового рынка", "закона о регулировании, контроле и надзоре финансового рынка", "закона № 474-II"],
    "credit_bureaus": ["закона о кредитных бюро", "закона о кредитных бюро и формировании кредитных историй", "закона № 573"],
    "payments": ["закона о платежах", "закона о платежах и платежных системах", "закона 11-VI"],
    "bankruptcy": ["закона о банкротстве", "закона о реабилитации и банкротстве", "закона № 176-V"],
}
CITATION_TEMPLATES = [
    "ст. {n} {law}",
    "статья {n} {law}",
    "Что сказано в статье {n} {law}?",
    "Какие требования устанавливает статья {n} {law}?",
    "Текст статьи {n} {law}",
    "Разъясни статью {n} {law}",
]


def articles() -> list[dict]:
    with open(DATA / "manifest.csv", encoding="utf-8") as f:
        laws = [row["id"] for row in csv.DictReader(f)]
    units, seen = [], set()
    for law in laws:
        text = (DATA / "laws" / f"{law}.txt").read_text(encoding="utf-8")
        for title, body in split_articles(text):
            ref = title.split(".")[0]
            usable = (title.startswith("Статья") and len(body) >= 500
                      and "исключ" not in body[:200].lower() and "утратил" not in body[:200].lower())
            if usable and (law, ref) not in seen:
                seen.add((law, ref))
                units.append({"law_id": law, "article": ref, "title": title, "body": body})
    return units


def stems(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[а-яёa-z]{4,}", text.lower())}


def copies_title(question: str, title: str) -> bool:
    heading = stems(title.split(".", 1)[-1])
    return len(heading) >= 3 and len(heading & stems(question)) / len(heading) >= 0.7


def ask_json(prompt: str) -> dict | None:
    raw = llm.chat("You write evaluation data. Output only what is asked.", prompt, temperature=0.7, max_tokens=400)
    match = re.search(r"\{.*\}", raw, re.S)
    try:
        return json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        return None


def generate(item: dict) -> dict | None:
    body = item["body"][:4000]
    out = ask_json(GENERATE.format(title=item["title"], body=body, style=STYLE[item["query_type"]]))
    if not out or not out.get("question") or copies_title(out["question"], item["title"]):
        return None
    verdict = llm.chat("Answer with one word.", CHECK.format(body=body, question=out["question"]), max_tokens=5)
    if not verdict.lower().startswith("yes"):
        return None
    return {**item, "question": out["question"].strip(), "key_fact": out.get("key_fact", "").strip(), "source": "llm"}


def citation(item: dict, rng: random.Random) -> dict:
    n = item["article"].removeprefix("Статья ")
    question = rng.choice(CITATION_TEMPLATES).format(n=n, law=rng.choice(LAW_CITED_AS[item["law_id"]]))
    return {**item, "question": question, "key_fact": item["title"], "source": "template"}


def main() -> None:
    rng = random.Random(SEED)
    pool = articles()
    rng.shuffle(pool)
    by_law: dict[str, list[dict]] = {}
    for unit in pool:
        by_law.setdefault(unit["law_id"], []).append(unit)

    def take(n: int) -> list[dict]:
        picked, laws = [], sorted(by_law)
        while len(picked) < n:
            for law in laws:
                if len(picked) < n and by_law[law]:
                    picked.append(by_law[law].pop())
        return picked

    rows: list[dict] = []
    for query_type in ("plain", "professional", "english"):
        candidates = [{**u, "query_type": query_type} for u in take(round(COUNTS[query_type] * OVERSAMPLE))]
        with ThreadPoolExecutor(12) as ex:
            kept = [r for r in ex.map(generate, candidates) if r]
        print(f"{query_type}: {len(kept)}/{len(candidates)} passed QC")
        rows += kept[: COUNTS[query_type]]
    rows += [citation({**u, "query_type": "citation"}, rng) for u in take(COUNTS["citation"])]

    with open(DATA / "eval_handwritten.csv", encoding="utf-8") as f:
        rows += [{"query_type": r["query_type"], "question": r["question"], "golds": r["golds"], "key_fact": "",
                  "source": "handwritten"} for r in csv.DictReader(f)]
    with open(DATA / "eval_module3.csv", encoding="utf-8") as f:
        rows += [{"query_type": "module3", "question": r["question"], "golds": f"{r['law_id']}:{r['article']}",
                  "key_fact": "", "source": "module3"} for r in csv.DictReader(f)]

    for r in rows:
        r.setdefault("golds", f"{r.get('law_id')}:{r.get('article')}")
    by_type: dict[str, list[dict]] = {}
    for r in rows:
        by_type.setdefault(r["query_type"], []).append(r)
    out = []
    for query_type, group in by_type.items():
        rng.shuffle(group)
        n_dev = 0 if query_type == "module3" else round(len(group) * 0.3)
        for i, r in enumerate(group):
            out.append({"id": f"{query_type}-{i + 1:02d}", "query_type": query_type, "split": "dev" if i < n_dev else "test",
                        "question": r["question"], "golds": r["golds"], "key_fact": r["key_fact"], "source": r["source"]})

    path = DATA / "eval_set.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    print(f"wrote {len(out)} questions to {path.relative_to(Path.cwd())}")


if __name__ == "__main__":
    main()
