import math
from collections import Counter
from functools import lru_cache

from lawrag import db

K1, B = 1.5, 0.75


@lru_cache(maxsize=1)
def index() -> tuple[dict[int, Counter], dict[int, int], dict[str, float], float]:
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT id, (unnest(tsv)).lexeme AS term, array_length((unnest(tsv)).positions, 1) AS tf FROM chunks"
        ).fetchall()
    docs: dict[int, Counter] = {}
    for r in rows:
        docs.setdefault(r["id"], Counter())[r["term"]] += r["tf"] or 1
    lengths = {d: sum(c.values()) for d, c in docs.items()}
    df = Counter(t for c in docs.values() for t in c)
    n = len(docs)
    idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
    return docs, lengths, idf, sum(lengths.values()) / n


def query_terms(query: str) -> list[str]:
    with db.connect() as conn:
        row = conn.execute("SELECT tsvector_to_array(to_tsvector('russian', %s)) AS terms", (query,)).fetchone()
    return row["terms"] or []


def search(query: str, k: int) -> list[tuple[int, float]]:
    docs, lengths, idf, avg_len = index()
    terms = [t for t in query_terms(query) if t in idf]
    scores = {}
    for doc_id, tf in docs.items():
        s = 0.0
        for t in terms:
            f = tf.get(t)
            if f:
                s += idf[t] * f * (K1 + 1) / (f + K1 * (1 - B + B * lengths[doc_id] / avg_len))
        if s:
            scores[doc_id] = s
    return sorted(scores.items(), key=lambda x: -x[1])[:k]
