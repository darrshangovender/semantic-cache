"""MemoryBackend directly, plus PgVectorBackend against a recording fake connection."""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from semantic_cache import MemoryBackend, PgVectorBackend, schema_sql
from semantic_cache.backends.pgvector import to_pgvector

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def vec(*xs: float) -> np.ndarray:
    v = np.array(xs, dtype=float)
    return v / np.linalg.norm(v)


# ---- MemoryBackend ----------------------------------------------------------------

def test_memory_roundtrip_and_nearest_ordering():
    b = MemoryBackend(3)
    b.upsert("ns", "h1", "p1", vec(1, 0, 0), "r1", "m", T0)
    b.upsert("ns", "h2", "p2", vec(1, 1, 0), "r2", "m", T0)
    entry, sim = b.nearest("ns", vec(1, 0.1, 0), T0 - timedelta(hours=1))
    assert entry.response == "r1" and sim > 0.99
    assert b.get_exact("ns", "h2", T0).response == "r2"
    assert b.get_exact("ns", "nope", T0) is None
    assert b.get_exact("other", "h1", T0) is None


def test_memory_rejects_wrong_shape_embedding():
    with pytest.raises(ValueError, match="shape"):
        MemoryBackend(3).upsert("ns", "h", "p", vec(1, 0), "r", "m", T0)


@pytest.mark.parametrize("kw", [{"dimension": 0}, {"dimension": 3, "max_entries": 0}])
def test_memory_rejects_bad_config(kw):
    with pytest.raises(ValueError):
        MemoryBackend(**kw)


def test_entries_without_a_vector_are_never_nearest():
    b = MemoryBackend(3)
    b.upsert("ns", "h", "p", None, "r", "m", T0)
    assert b.nearest("ns", vec(1, 0, 0), T0 - timedelta(hours=1)) is None
    assert b.get_exact("ns", "h", T0).response == "r"


def test_nearest_on_empty_or_unknown_namespace_is_none():
    b = MemoryBackend(3)
    assert b.nearest("ns", vec(1, 0, 0), T0) is None
    b.upsert("ns", "h", "p", vec(1, 0, 0), "r", "m", T0)
    assert b.nearest("other", vec(1, 0, 0), T0) is None


def test_ties_resolve_to_the_oldest_slot_deterministically():
    b = MemoryBackend(3)
    for i in range(5):
        b.upsert("ns", f"h{i}", f"p{i}", vec(1, 0, 0), f"r{i}", "m", T0)
    assert b.nearest("ns", vec(1, 0, 0), T0 - timedelta(hours=1))[0].response == "r0"


def test_nearest_ignores_expired_rows_even_if_closer():
    b = MemoryBackend(3)
    b.upsert("ns", "old", "p", vec(1, 0, 0), "OLD", "m", T0)
    b.upsert("ns", "new", "p2", vec(1, 1, 0), "NEW", "m", T0 + timedelta(hours=5))
    entry, _ = b.nearest("ns", vec(1, 0, 0), T0 + timedelta(hours=1))
    assert entry.response == "NEW"


def test_record_hit_on_unknown_id_is_a_noop():
    MemoryBackend(3).record_hit(999, T0)


def test_record_hit_after_eviction_is_a_noop():
    b = MemoryBackend(3, max_entries=1)
    b.upsert("ns", "h1", "p1", vec(1, 0, 0), "r1", "m", T0)
    first = b.get_exact("ns", "h1", T0)
    b.upsert("ns", "h2", "p2", vec(0, 1, 0), "r2", "m", T0 + timedelta(seconds=1))
    b.record_hit(first.id, T0)               # entry gone: must not raise or resurrect
    assert b.count() == 1 and b.get_exact("ns", "h1", T0) is None


def test_ids_are_unique_and_stable_across_upsert():
    b = MemoryBackend(3)
    b.upsert("ns", "h1", "p", vec(1, 0, 0), "a", "m", T0)
    b.upsert("ns", "h2", "p", vec(0, 1, 0), "b", "m", T0)
    id1 = b.get_exact("ns", "h1", T0).id
    b.upsert("ns", "h1", "p", vec(1, 0, 0), "a2", "m", T0)
    assert b.get_exact("ns", "h1", T0).id == id1
    assert b.get_exact("ns", "h2", T0).id != id1


def test_counts_per_namespace_and_total():
    b = MemoryBackend(3)
    b.upsert("a", "h1", "p", vec(1, 0, 0), "r", "m", T0)
    b.upsert("a", "h2", "p", vec(1, 0, 0), "r", "m", T0)
    b.upsert("b", "h1", "p", vec(1, 0, 0), "r", "m", T0)
    assert (b.count(), b.count("a"), b.count("b"), b.count("zzz")) == (3, 2, 1, 0)


# ---- pgvector: schema ---------------------------------------------------------------

def test_schema_file_matches_the_generator():
    path = Path(__file__).resolve().parent.parent / "semantic_cache" / "schema.sql"
    assert path.read_text(encoding="utf-8").replace("\r\n", "\n") == schema_sql(1536)


def test_schema_sql_uses_the_requested_dimension_and_table():
    sql = schema_sql(384, "my_cache")
    assert "vector(384)" in sql and "CREATE TABLE IF NOT EXISTS my_cache" in sql
    assert "vector(1536)" not in sql


@pytest.mark.parametrize("dim,table", [(0, "t"), (-3, "t"), (1.5, "t"), (3, "t; DROP TABLE x"),
                                       (3, "1abc"), (3, "a b")])
def test_schema_sql_rejects_bad_arguments(dim, table):
    with pytest.raises(ValueError):
        schema_sql(dim, table)


def test_to_pgvector_literal():
    assert to_pgvector(np.array([1.0, 0.5, 0.0])) == "[1,0.5,0]"


# ---- pgvector: SQL via a recording fake ------------------------------------------------

class FakeCursor:
    def __init__(self, row=None, rowcount=0):
        self._row, self.rowcount = row, rowcount

    def fetchone(self):
        return self._row


class FakeConn:
    def __init__(self, responder):
        self.log: list[tuple[str, tuple]] = []
        self._responder = responder

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=()):
        self.log.append((" ".join(sql.split()), params))
        return self._responder(sql, params)


def backend_with(responder=lambda s, p: FakeCursor(), **kw):
    conn = FakeConn(responder)
    return PgVectorBackend(dimension=3, connect=lambda: conn, **kw), conn


ROW = (7, "ns", "h", "the prompt", "the answer", "m", T0, T0, 4)


def test_get_exact_filters_on_namespace_hash_and_ttl():
    b, conn = backend_with(lambda s, p: FakeCursor(ROW))
    entry = b.get_exact("ns", "h", T0)
    sql, params = conn.log[0]
    assert "WHERE namespace = %s AND prompt_hash = %s AND created_at >= %s" in sql
    assert params == ("ns", "h", T0)
    assert entry.id == 7 and entry.response == "the answer" and entry.hit_count == 4


def test_get_exact_none_when_no_row():
    b, _ = backend_with()
    assert b.get_exact("ns", "h", T0) is None


def test_nearest_orders_by_cosine_distance_and_converts_to_similarity():
    b, conn = backend_with(lambda s, p: FakeCursor(ROW + (0.93,)))
    entry, sim = b.nearest("ns", vec(1, 0, 0), T0)
    sql, params = conn.log[0]
    assert "1 - (embedding <=> %s::vector) AS sim" in sql
    assert "ORDER BY embedding <=> %s::vector LIMIT 1" in sql
    assert "embedding IS NOT NULL" in sql and "namespace = %s AND created_at >= %s" in sql
    assert params[0] == params[3] == "[1,0,0]" and params[1] == "ns" and params[2] == T0
    assert (entry.id, sim) == (7, 0.93)


def test_nearest_with_zero_vector_does_not_query_the_database():
    b, conn = backend_with()
    assert b.nearest("ns", np.zeros(3), T0) is None
    assert conn.log == []


def test_nearest_none_when_table_has_no_candidate():
    b, _ = backend_with(lambda s, p: FakeCursor(None))
    assert b.nearest("ns", vec(1, 0, 0), T0) is None
    b2, _ = backend_with(lambda s, p: FakeCursor(ROW + (None,)))
    assert b2.nearest("ns", vec(1, 0, 0), T0) is None


def test_upsert_is_an_insert_on_conflict_update_with_the_callers_clock():
    b, conn = backend_with()
    b.upsert("ns", "h", "prompt", vec(1, 0, 0), "resp", "model", T0)
    sql, params = conn.log[0]
    assert sql.startswith("INSERT INTO semantic_cache_entries")
    assert "ON CONFLICT (namespace, prompt_hash) DO UPDATE SET" in sql
    assert "created_at = EXCLUDED.created_at" in sql and "NOW()" not in sql
    assert params == ("ns", "h", "prompt", "[1,0,0]", "resp", "model", T0, T0)


def test_upsert_with_no_or_zero_embedding_stores_null():
    b, conn = backend_with()
    b.upsert("ns", "h", "p", None, "r", "m", T0)
    b.upsert("ns", "h", "p", np.zeros(3), "r", "m", T0)
    assert conn.log[0][1][3] is None and conn.log[1][1][3] is None


def test_record_hit_invalidate_purge_count_sql():
    b, conn = backend_with(lambda s, p: FakeCursor((12,), rowcount=3))
    b.record_hit(5, T0)
    assert b.invalidate("ns") == 3
    assert b.purge_expired(T0) == 3
    assert b.count() == 12 and b.count("ns") == 12
    statements = [s for s, _ in conn.log]
    assert statements[0].startswith("UPDATE semantic_cache_entries SET hit_count = hit_count + 1")
    assert statements[1] == "DELETE FROM semantic_cache_entries WHERE namespace = %s"
    assert statements[2] == "DELETE FROM semantic_cache_entries WHERE created_at < %s"
    assert "WHERE namespace = %s" in statements[4]


def test_user_values_are_always_parameters_never_interpolated():
    b, conn = backend_with(lambda s, p: FakeCursor(ROW + (0.9,)))
    nasty = "x'; DROP TABLE semantic_cache_entries; --"
    b.get_exact(nasty, nasty, T0)
    b.nearest(nasty, vec(1, 0, 0), T0)
    b.upsert(nasty, nasty, nasty, vec(1, 0, 0), nasty, nasty, T0)
    for sql, _ in conn.log:
        assert "DROP" not in sql


def test_custom_table_name_is_validated_and_used():
    b, conn = backend_with(lambda s, p: FakeCursor((0,)), table="cache_v2")
    b.count()
    assert "FROM cache_v2" in conn.log[0][0]
    with pytest.raises(ValueError, match="invalid table name"):
        PgVectorBackend(dimension=3, connect=lambda: None, table="a; DROP")


def test_ensure_schema_detects_a_dimension_mismatch():
    b, conn = backend_with(lambda s, p: FakeCursor((1536,)))
    with pytest.raises(ValueError, match=r"vector\(1536\).*3-dimensional"):
        b.ensure_schema()
    assert conn.log[0][0].startswith("-- Run once") or "CREATE TABLE" in conn.log[0][0]


def test_ensure_schema_ok_when_dimension_matches_or_table_new():
    backend_with(lambda s, p: FakeCursor((3,)))[0].ensure_schema()
    backend_with(lambda s, p: FakeCursor(None))[0].ensure_schema()


def test_constructor_needs_exactly_one_of_dsn_or_connect():
    with pytest.raises(ValueError, match="exactly one"):
        PgVectorBackend(dimension=3)
    with pytest.raises(ValueError, match="exactly one"):
        PgVectorBackend("postgresql://x", dimension=3, connect=lambda: None)
    with pytest.raises(ValueError):
        PgVectorBackend(dimension=0, connect=lambda: None)


def test_missing_psycopg_gives_an_actionable_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "psycopg", None)       # makes `import psycopg` fail
    with pytest.raises(ImportError, match=r"semantic-cache\[pgvector\]"):
        PgVectorBackend("postgresql://x", dimension=3)


def test_dsn_is_passed_to_psycopg_connect(monkeypatch):
    seen = []
    def connect(dsn):
        seen.append(dsn)
        return FakeConn(lambda s, p: FakeCursor((0,)))

    fake = SimpleNamespace(connect=connect)
    monkeypatch.setitem(sys.modules, "psycopg", fake)
    PgVectorBackend("postgresql://u:p@h/db", dimension=3).count()
    assert seen == ["postgresql://u:p@h/db"]


def test_semantic_cache_accepts_a_dsn_string(monkeypatch):
    from semantic_cache import SemanticCache
    from tests.conftest import ScriptedEmbedder

    monkeypatch.setitem(sys.modules, "psycopg", SimpleNamespace(connect=lambda dsn: None))
    cache = SemanticCache("postgresql://x", embedder=ScriptedEmbedder())
    assert isinstance(cache.backend, PgVectorBackend) and cache.backend.dimension == 4


def test_semantic_cache_over_the_pgvector_backend_issues_the_expected_statements(clock):
    """End to end through SemanticCache with the fake: miss -> embed once -> insert."""
    from semantic_cache import SemanticCache
    from tests.conftest import ScriptedEmbedder

    def responder(sql, params):
        return FakeCursor(None)

    conn = FakeConn(responder)
    emb = ScriptedEmbedder({"q": [1.0, 0.0, 0.0, 0.0]})
    cache = SemanticCache(PgVectorBackend(dimension=4, connect=lambda: conn),
                          embedder=emb, clock=clock)
    assert cache.get_or_compute("ns", "q", lambda p: "A", model="m") == "A"
    kinds = [s.split()[0] for s, _ in conn.log]
    assert kinds == ["SELECT", "SELECT", "INSERT"]       # exact probe, nearest, upsert
    assert emb.calls == ["q"]
