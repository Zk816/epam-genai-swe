from dataclasses import dataclass
from functools import lru_cache

from lawrag import db, llm
from lawrag.config import settings
from lawrag.retrieval import CONFIGS, Hit

PROMPT_VERSION = "v1"
SYSTEM = """You are a legal assistant for Kazakhstan's banking laws.
Answer only from the numbered sources in the user message. Cite every claim as [n].
If a source law is marked as repealed, say so in the answer.
If the sources do not contain the answer, say that the documents do not cover it.
Answer in the language of the question."""


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[dict]


@lru_cache(maxsize=1)
def laws() -> dict[str, dict]:
    with db.connect() as conn:
        return {r["id"]: r for r in conn.execute("SELECT id, title, number, status, url FROM laws").fetchall()}


def as_source(hit: Hit) -> dict:
    law = laws()[hit.law_id]
    return {"law_id": hit.law_id, "article": hit.article, "text": hit.text, "title": law["title"],
            "number": law["number"], "status": law["status"], "url": law["url"]}


def retrieve(question: str, k: int = settings.top_k, config: str = settings.retriever) -> list[dict]:
    return [as_source(h) for h in CONFIGS[config](question, k)]


def build_prompt(question: str, sources: list[dict]) -> str:
    blocks = []
    for i, s in enumerate(sources, 1):
        status = "" if s["status"] == "in force" else f" ({s['status']})"
        blocks.append(f"[{i}] {s['title']} № {s['number']}{status}, {s['article']}\n{s['text']}")
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def answer(question: str, k: int = settings.top_k, config: str = settings.retriever) -> Answer:
    sources = retrieve(question, k, config)
    return Answer(text=llm.chat(SYSTEM, build_prompt(question, sources)), sources=sources)
