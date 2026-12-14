from collections.abc import Callable
from dataclasses import dataclass

from lawrag import db
from lawrag.embeddings import embed_query


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    law_id: str
    article: str
    text: str


VECTOR_SQL = """
SELECT id, law_id, article, text FROM chunks
ORDER BY {column} <=> %(v)s
LIMIT %(k)s
"""


def vector_search(query: str, k: int, column: str = "embedding") -> list[Hit]:
    with db.connect() as conn:
        rows = conn.execute(VECTOR_SQL.format(column=column), {"v": embed_query(query), "k": k}).fetchall()
    return [Hit(r["id"], r["law_id"], r["article"], r["text"]) for r in rows]


CONFIGS: dict[str, Callable[[str, int], list[Hit]]] = {
    "baseline": vector_search,
}
