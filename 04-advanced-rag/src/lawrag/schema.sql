CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS laws (
    id       TEXT PRIMARY KEY,
    title    TEXT NOT NULL,
    number   TEXT NOT NULL,
    adopted  DATE NOT NULL,
    status   TEXT NOT NULL,
    topic    TEXT NOT NULL,
    url      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id         BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    law_id     TEXT NOT NULL REFERENCES laws(id) ON DELETE CASCADE,
    ordinal    INT  NOT NULL,
    article    TEXT NOT NULL,
    text       TEXT NOT NULL,
    embedding  vector(1024) NOT NULL,
    UNIQUE (law_id, ordinal)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);

ALTER TABLE chunks ADD COLUMN IF NOT EXISTS header TEXT;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embedding_ctx vector(1024);
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS tsv tsvector;

CREATE INDEX IF NOT EXISTS chunks_embedding_ctx_hnsw ON chunks USING hnsw (embedding_ctx vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
