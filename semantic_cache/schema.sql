-- Run once against your Postgres database before using the pgvector backend.
-- Needs the pgvector extension (>= 0.5 for the HNSW index).

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS semantic_cache_entries (
    id              BIGSERIAL PRIMARY KEY,
    namespace       TEXT NOT NULL,
    prompt_hash     TEXT NOT NULL,
    prompt          TEXT NOT NULL,
    embedding       vector(1536),
    response        TEXT NOT NULL,
    model           TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_hit_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    hit_count       INTEGER NOT NULL DEFAULT 0,
    UNIQUE(namespace, prompt_hash)
);

CREATE INDEX IF NOT EXISTS idx_semantic_cache_entries_embedding ON semantic_cache_entries USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_semantic_cache_entries_created_at ON semantic_cache_entries (created_at);
