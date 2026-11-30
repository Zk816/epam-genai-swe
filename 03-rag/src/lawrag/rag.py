from dataclasses import dataclass

from lawrag import db, llm
from lawrag.config import settings
from lawrag.embeddings import embed_query

SYSTEM = """You are a legal assistant for Kazakhstan's banking laws.
Answer only from the numbered sources in the user message. Cite every claim as [n].
If a source law is marked as repealed, say so in the answer.
If the sources do not contain the answer, say that the documents do not cover it.
Answer in the language of the question."""


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[dict]


def retrieve(question: str, k: int = settings.top_k) -> list[dict]:
    return db.search(embed_query(question), k)


def build_prompt(question: str, sources: list[dict]) -> str:
    blocks = []
    for i, s in enumerate(sources, 1):
        status = "" if s["status"] == "in force" else f" ({s['status']})"
        blocks.append(f"[{i}] {s['title']} № {s['number']}{status}, {s['article']}\n{s['text']}")
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def answer(question: str, k: int = settings.top_k) -> Answer:
    sources = retrieve(question, k)
    return Answer(text=llm.chat(SYSTEM, build_prompt(question, sources)), sources=sources)
