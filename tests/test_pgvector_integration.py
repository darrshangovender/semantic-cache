"""Runs against a real Postgres with pgvector. Skipped unless SEMANTIC_CACHE_TEST_DSN is set.

    docker compose up -d
    export SEMANTIC_CACHE_TEST_DSN=postgresql://cache:cache@localhost:5433/cache
    pytest tests/test_pgvector_integration.py

NOT RUN by the author of this version (no database was available): treat a first run as
the real test of the SQL in `semantic_cache/backends/pgvector.py`.
"""

from __future__ import annotations

import os
import uuid

import pytest

DSN = os.environ.get("SEMANTIC_CACHE_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="SEMANTIC_CACHE_TEST_DSN not set")


@pytest.fixture
def cache():
    pytest.importorskip("psycopg")
    from semantic_cache import HashingEmbedder, PgVectorBackend, SemanticCache

    table = "sc_test_" + uuid.uuid4().hex[:8]
    emb = HashingEmbedder(dimension=64)
    backend = PgVectorBackend(DSN, dimension=64, table=table)
    backend.ensure_schema()
    try:
        yield SemanticCache(backend, embedder=emb, similarity_threshold=0.9)
    finally:
        with backend._connect() as conn:
            conn.execute(f"DROP TABLE IF EXISTS {table}")


def test_store_exact_and_semantic_hit_and_namespace_isolation(cache):
    cache.store("ns", "cancel my subscription please", "R", "m")
    assert cache.lookup("ns", "cancel my subscription please") == "R"
    assert cache.lookup("ns", "please cancel my subscription") == "R"
    assert cache.lookup("other", "cancel my subscription please") is None
    assert cache.size("ns") == 1
    assert cache.invalidate("ns") == 1
