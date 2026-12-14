from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache, partial

from sentence_transformers import CrossEncoder

from lawrag import bm25, db
from lawrag.config import settings
from lawrag.embeddings import embed_query

RRF_K = 60
CANDIDATES = 50
RERANK_DEPTH = 30
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    law_id: str
    article: str
    text: str
    header: str = ""


VECTOR_SQL = "SELECT id, law_id, article, text, header FROM chunks ORDER BY {column} <=> %(v)s LIMIT %(k)s"
BY_ID_SQL = "SELECT id, law_id, article, text, header FROM chunks WHERE id = ANY(%(ids)s)"


def as_hit(r: dict) -> Hit:
    return Hit(r["id"], r["law_id"], r["article"], r["text"], r["header"] or "")


def vector_search(query: str, k: int, column: str = "embedding") -> list[Hit]:
    with db.connect() as conn:
        rows = conn.execute(VECTOR_SQL.format(column=column), {"v": embed_query(query), "k": k}).fetchall()
    return [as_hit(r) for r in rows]


def fetch(ids: list[int]) -> list[Hit]:
    with db.connect() as conn:
        rows = {r["id"]: as_hit(r) for r in conn.execute(BY_ID_SQL, {"ids": ids}).fetchall()}
    return [rows[i] for i in ids]


def hybrid_search(query: str, k: int, columns: tuple[str, ...] = ("embedding_ctx",)) -> list[Hit]:
    rankings = [[h.chunk_id for h in vector_search(query, CANDIDATES, c)] for c in columns]
    rankings.append([doc_id for doc_id, _ in bm25.search(query, CANDIDATES)])
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, 1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1 / (RRF_K + rank)
    return fetch(sorted(fused, key=lambda d: -fused[d])[:k])


@lru_cache(maxsize=1)
def reranker() -> CrossEncoder:
    return CrossEncoder(RERANK_MODEL, device=settings.embed_device, max_length=512)


def reranked(query: str, k: int, first_stage: Callable[[str, int], list[Hit]]) -> list[Hit]:
    candidates = first_stage(query, RERANK_DEPTH)
    scores = reranker().predict([(query, f"{h.header}\n{h.text[:1500]}") for h in candidates], batch_size=16)
    order = sorted(range(len(candidates)), key=lambda i: -scores[i])
    return [candidates[i] for i in order[:k]]


CONFIGS: dict[str, Callable[[str, int], list[Hit]]] = {
    "baseline": vector_search,
    "ctx": partial(vector_search, column="embedding_ctx"),
    "hybrid": hybrid_search,
    "hybrid_rerank": partial(reranked, first_stage=hybrid_search),
    "hybrid3": partial(hybrid_search, columns=("embedding", "embedding_ctx")),
    "hybrid3_rerank": partial(reranked, first_stage=partial(hybrid_search, columns=("embedding", "embedding_ctx"))),
    "baseline_rerank": partial(reranked, first_stage=vector_search),
}
