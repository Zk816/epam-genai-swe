from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from lawrag.chunking import Chunk
from lawrag.config import settings

SCHEMA = Path(__file__).with_name("schema.sql")

SEARCH_SQL = """
SELECT c.text, c.article, l.title, l.number, l.status, l.url,
       1 - (c.embedding <=> %(v)s) AS similarity
FROM chunks c JOIN laws l ON l.id = c.law_id
ORDER BY c.embedding <=> %(v)s
LIMIT %(k)s
"""


@contextmanager
def connect() -> Iterator[psycopg.Connection]:
    with psycopg.connect(settings.database_url, row_factory=dict_row) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        yield conn


def init_schema() -> None:
    with connect() as conn:
        conn.execute(SCHEMA.read_text())


def save_law(law: dict, chunks: list[Chunk], vectors: np.ndarray) -> None:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """INSERT INTO laws (id, title, number, adopted, status, topic, url)
               VALUES (%(id)s, %(title)s, %(number)s, %(adopted)s, %(status)s, %(topic)s, %(url)s)
               ON CONFLICT (id) DO UPDATE SET title = EXCLUDED.title, number = EXCLUDED.number,
                   adopted = EXCLUDED.adopted, status = EXCLUDED.status, topic = EXCLUDED.topic, url = EXCLUDED.url""",
            law,
        )
        cur.execute("DELETE FROM chunks WHERE law_id = %s", (law["id"],))
        cur.executemany(
            "INSERT INTO chunks (law_id, ordinal, article, text, embedding) VALUES (%s, %s, %s, %s, %s)",
            [(law["id"], c.ordinal, c.article, c.text, v) for c, v in zip(chunks, vectors)],
        )


def search(vector: np.ndarray, k: int) -> list[dict]:
    with connect() as conn:
        return conn.execute(SEARCH_SQL, {"v": vector, "k": k}).fetchall()


def counts() -> dict[str, int]:
    with connect() as conn:
        return {t: conn.execute(f"SELECT count(*) AS n FROM {t}").fetchone()["n"] for t in ("laws", "chunks")}
