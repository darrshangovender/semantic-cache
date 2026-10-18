"""Postgres + pgvector backend (optional extra: `pip install semantic-cache[pgvector]`).

STATUS: unit-tested against a recording fake connection only. The one test that
talks to a real server (`tests/test_pgvector_integration.py`) is skipped unless
`SEMANTIC_CACHE_TEST_DSN` is set; it has not been run by the author of this
version. Treat the SQL as reviewed, not battle-tested.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime
from typing import Any

import numpy as np

from .base import CacheEntry

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,40}$")   # index names add a prefix: stay < 63 chars

#: pgvector's HNSW and IVFFlat indexes support at most this many dimensions for `vector`.
MAX_INDEXED_DIMENSIONS = 2000


def schema_sql(dimension: int, table: str = "semantic_cache_entries") -> str:
    """DDL for the cache table. `dimension` must match the embedder."""
    if not isinstance(dimension, int) or dimension < 1:
        raise ValueError("dimension must be a positive integer")
    if not _IDENT.match(table):
        raise ValueError(f"invalid table name {table!r}")
    if dimension <= MAX_INDEXED_DIMENSIONS:
        vector_index = (f"CREATE INDEX IF NOT EXISTS idx_{table}_embedding ON {table} "
                        "USING hnsw (embedding vector_cosine_ops);")
    else:
        vector_index = (
            f"-- {dimension} dimensions exceed pgvector's {MAX_INDEXED_DIMENSIONS}-dimension "
            "index limit: no vector index is created (lookups scan exactly)."
        )
    return f"""-- Run once against your Postgres database before using the pgvector backend.
-- Needs the pgvector extension (>= 0.5 for the HNSW index).

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS {table} (
    id              BIGSERIAL PRIMARY KEY,
    namespace       TEXT NOT NULL,
    prompt_hash     TEXT NOT NULL,
    prompt          TEXT NOT NULL,
    embedding       vector({dimension}),
    response        TEXT NOT NULL,
    model           TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_hit_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    hit_count       INTEGER NOT NULL DEFAULT 0,
    UNIQUE(namespace, prompt_hash)
);

{vector_index}
CREATE INDEX IF NOT EXISTS idx_{table}_created_at ON {table} (created_at);
"""


def to_pgvector(v: np.ndarray) -> str:
    """pgvector text literal: '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{float(x):.8g}" for x in v) + "]"


_COLUMNS = "id, namespace, prompt_hash, prompt, response, model, created_at, last_hit_at, hit_count"


def _entry(row: tuple) -> CacheEntry:
    return CacheEntry(
        id=row[0], namespace=row[1], prompt_hash=row[2], prompt=row[3], response=row[4],
        model=row[5], created_at=row[6], last_hit_at=row[7], hit_count=row[8],
    )


class PgVectorBackend:
    """Cache storage in Postgres.

    A new connection is opened per operation unless you pass `connect`, a
    zero-argument callable returning a connection context manager (for example
    `pool.connection` from `psycopg_pool`).
    """

    def __init__(
        self,
        dsn: str | None = None,
        *,
        dimension: int,
        connect: Callable[[], Any] | None = None,
        table: str = "semantic_cache_entries",
    ) -> None:
        if (dsn is None) == (connect is None):
            raise ValueError("pass exactly one of `dsn` or `connect`")
        if not _IDENT.match(table):
            raise ValueError(f"invalid table name {table!r}")
        if dimension < 1:
            raise ValueError("dimension must be >= 1")
        if connect is None:
            try:
                import psycopg
            except ImportError as e:
                raise ImportError(
                    "the pgvector backend needs psycopg: pip install 'semantic-cache[pgvector]'"
                ) from e
            connect = lambda: psycopg.connect(dsn)  # noqa: E731
        self._connect = connect
        self.dimension = dimension
        self.table = table

    # ---- schema ----

    def ensure_schema(self) -> None:
        """Create the table if missing and check an existing one has our dimension."""
        with self._connect() as conn:
            conn.execute(schema_sql(self.dimension, self.table))
            row = conn.execute(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = %s::regclass AND attname = 'embedding'",
                (self.table,),
            ).fetchone()
        if row is not None and row[0] not in (self.dimension, -1):      # -1: untyped `vector`
            raise ValueError(
                f"table {self.table!r} has vector({row[0]}) but the embedder produces "
                f"{self.dimension}-dimensional vectors"
            )

    # ---- reads ----

    def get_exact(self, namespace: str, prompt_hash: str, min_created_at: datetime):
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {_COLUMNS} FROM {self.table} "
                "WHERE namespace = %s AND prompt_hash = %s AND created_at >= %s",
                (namespace, prompt_hash, min_created_at),
            ).fetchone()
        return _entry(row) if row else None

    def nearest(self, namespace: str, embedding: np.ndarray, min_created_at: datetime):
        if not np.any(embedding):
            return None  # cosine distance to a zero vector is NaN
        vec = to_pgvector(embedding)
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {_COLUMNS}, 1 - (embedding <=> %s::vector) AS sim FROM {self.table} "
                "WHERE namespace = %s AND created_at >= %s AND embedding IS NOT NULL "
                "ORDER BY embedding <=> %s::vector LIMIT 1",
                (vec, namespace, min_created_at, vec),
            ).fetchone()
        if not row or row[9] is None:
            return None
        return _entry(row[:9]), float(row[9])

    # ---- writes ----

    def upsert(
        self, namespace: str, prompt_hash: str, prompt: str, embedding: np.ndarray | None,
        response: str, model: str, now: datetime,
    ) -> None:
        vec = to_pgvector(embedding) if embedding is not None and np.any(embedding) else None
        with self._connect() as conn:
            conn.execute(
                f"INSERT INTO {self.table} "
                "(namespace, prompt_hash, prompt, embedding, response, model, created_at, "
                "last_hit_at) VALUES (%s, %s, %s, %s::vector, %s, %s, %s, %s) "
                "ON CONFLICT (namespace, prompt_hash) DO UPDATE SET "
                "prompt = EXCLUDED.prompt, embedding = EXCLUDED.embedding, "
                "response = EXCLUDED.response, model = EXCLUDED.model, "
                "created_at = EXCLUDED.created_at",
                (namespace, prompt_hash, prompt, vec, response, model, now, now),
            )

    def record_hit(self, entry_id: int, now: datetime) -> None:
        with self._connect() as conn:
            conn.execute(
                f"UPDATE {self.table} SET hit_count = hit_count + 1, last_hit_at = %s "
                "WHERE id = %s",
                (now, entry_id),
            )

    def invalidate(self, namespace: str) -> int:
        with self._connect() as conn:
            cur = conn.execute(f"DELETE FROM {self.table} WHERE namespace = %s", (namespace,))
            return cur.rowcount

    def purge_expired(self, min_created_at: datetime) -> int:
        with self._connect() as conn:
            cur = conn.execute(f"DELETE FROM {self.table} WHERE created_at < %s", (min_created_at,))
            return cur.rowcount

    def count(self, namespace: str | None = None) -> int:
        with self._connect() as conn:
            if namespace is None:
                row = conn.execute(f"SELECT count(*) FROM {self.table}").fetchone()
            else:
                row = conn.execute(
                    f"SELECT count(*) FROM {self.table} WHERE namespace = %s", (namespace,),
                ).fetchone()
        return int(row[0])
