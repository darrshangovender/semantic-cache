"""Regression tests for defects found by independent review (and mutants that survived it)."""

from __future__ import annotations

import shutil
import subprocess
import warnings
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from benchmarks import threshold_sweep as ts
from semantic_cache import (
    HashingEmbedder,
    MemoryBackend,
    PgVectorBackend,
    SemanticCache,
    schema_sql,
)
from semantic_cache.backends.pgvector import MAX_INDEXED_DIMENSIONS, to_pgvector
from semantic_cache.cache import MAX_TTL_HOURS, _hash
from tests.conftest import ScriptedEmbedder, unit_at_angle

ROOT = Path(__file__).resolve().parent.parent
T0 = datetime(2026, 1, 1, tzinfo=UTC)
X = [1.0, 0.0, 0.0, 0.0]


def vec(*xs):
    v = np.array(xs, dtype=float)
    return v / np.linalg.norm(v)


# ---- the data files must reach a clone ----------------------------------------------------------

@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_gitignore_does_not_hide_the_benchmark_data(tmp_path):
    """`data/*` with only yml exceptions ignored data/support_pairs.jsonl: a fresh clone then
    failed at test collection."""
    shutil.copy(ROOT / ".gitignore", tmp_path / ".gitignore")
    (tmp_path / "data").mkdir()
    for name in ("support_pairs.jsonl", "README.md"):
        shutil.copy(ROOT / "data" / name, tmp_path / "data" / name)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    for name in ("support_pairs.jsonl", "README.md"):
        r = subprocess.run(["git", "check-ignore", "-q", f"data/{name}"], cwd=tmp_path)
        assert r.returncode == 1, f"data/{name} is git-ignored"


# ---- eviction and hit bookkeeping --------------------------------------------------------------

def table4():
    return ScriptedEmbedder({"a": [1.0, 0, 0, 0], "b": [0, 1.0, 0, 0], "c": [0, 0, 1.0, 0],
                             "d": [0, 0, 0, 1.0]})


def test_expired_entries_are_evicted_before_live_ones(clock):
    cache = SemanticCache(embedder=table4(), clock=clock, ttl_hours=1, max_entries=2)
    cache.store("ns", "a", "A", "m")
    clock.advance(minutes=50)
    cache.store("ns", "b", "B", "m")
    clock.advance(minutes=20)                    # a is 70 minutes old (expired), b is 20
    cache.store("ns", "c", "C", "m")             # over capacity: the expired a must go
    assert cache.lookup("ns", "b") == "B" and cache.lookup("ns", "c") == "C"
    assert cache.lookup("ns", "a") is None


def test_a_restored_entry_is_not_the_first_eviction_victim(clock):
    cache = SemanticCache(embedder=table4(), clock=clock, ttl_hours=1, max_entries=2)
    cache.store("ns", "a", "A", "m")
    cache.store("ns", "b", "B", "m")
    clock.advance(minutes=90)                    # both expired
    cache.store("ns", "a", "A2", "m")            # a re-stored: fresh
    cache.store("ns", "c", "C", "m")             # must evict the expired b, not the fresh a
    assert cache.lookup("ns", "a") == "A2"
    assert cache.lookup("ns", "b") is None


def test_upsert_marks_the_entry_as_just_used():
    b = MemoryBackend(3)
    b.upsert("ns", "h", "p", vec(1, 0, 0), "r", "m", T0)
    b.upsert("ns", "h", "p", vec(1, 0, 0), "r2", "m", T0 + timedelta(hours=5))
    assert b.get_exact("ns", "h", T0).last_hit_at == T0 + timedelta(hours=5)


def test_eviction_never_removes_the_entry_being_written_even_when_it_is_the_oldest():
    b = MemoryBackend(3, max_entries=2)
    b.upsert("ns", "h1", "p1", vec(1, 0, 0), "r1", "m", T0 + timedelta(hours=2))
    b.upsert("ns", "h2", "p2", vec(0, 1, 0), "r2", "m", T0 + timedelta(hours=3))
    b.upsert("ns", "h0", "p0", vec(0, 0, 1), "r0", "m", T0)             # oldest timestamp, newest write
    assert b.get_exact("ns", "h0", T0 - timedelta(days=1)) is not None
    assert b.count() == 2


def test_a_semantic_hit_is_recorded_on_the_matched_entry(make_cache, clock):
    cache, _ = make_cache({"stored": X, "query": unit_at_angle(5)})
    cache.store("ns", "stored", "R", "m")
    clock.advance(minutes=3)
    assert cache.lookup("ns", "query") == "R"
    e = cache.backend.get_exact("ns", _hash("stored"), clock.now - cache.ttl)
    assert e.hit_count == 1 and e.last_hit_at == clock.now


def test_lru_eviction_uses_semantic_hits_too(clock):
    emb = ScriptedEmbedder({"a": [1.0, 0, 0, 0], "a2": unit_at_angle(3), "b": [0, 1.0, 0, 0],
                            "c": [0, 0, 1.0, 0]})
    cache = SemanticCache(embedder=emb, clock=clock, max_entries=2, similarity_threshold=0.9)
    cache.store("ns", "a", "A", "m")
    clock.advance(seconds=1)
    cache.store("ns", "b", "B", "m")
    clock.advance(seconds=1)
    assert cache.lookup("ns", "a2") == "A"       # semantic hit refreshes a
    clock.advance(seconds=1)
    cache.store("ns", "c", "C", "m")             # b is now the least recently used
    assert cache.lookup("ns", "b") is None and cache.lookup("ns", "a") == "A"


def test_invalidate_forgets_ids_so_late_hit_records_are_no_ops():
    b = MemoryBackend(3)
    b.upsert("ns", "h", "p", vec(1, 0, 0), "r", "m", T0)
    entry_id = b.get_exact("ns", "h", T0).id
    assert b.invalidate("ns") == 1
    assert b._by_id == {}
    b.record_hit(entry_id, T0)                   # must not raise or resurrect anything
    assert b.count() == 0


def test_purged_slots_leave_no_vector_or_timestamp_behind():
    b = MemoryBackend(3)
    b.upsert("ns", "h", "p", vec(1, 0, 0), "r", "m", T0)
    assert b.purge_expired(T0 + timedelta(hours=1)) == 1
    shard = b._shards["ns"]
    assert not shard.has_vec.any() and np.isneginf(shard.created).all() and not shard.vecs.any()
    assert b.nearest("ns", vec(1, 0, 0), T0 - timedelta(days=365)) is None


def test_purge_keeps_an_entry_exactly_at_the_cutoff():
    b = MemoryBackend(3)
    b.upsert("ns", "h", "p", vec(1, 0, 0), "r", "m", T0)
    assert b.purge_expired(T0) == 0              # created_at == cutoff: still valid
    assert b.purge_expired(T0 + timedelta(microseconds=1)) == 1


# ---- numerics -----------------------------------------------------------------------------------------

def test_identical_unnormalised_vectors_hit_a_threshold_of_one_despite_rounding():
    """[3,4,0,0] normalises to exactly 1.0 self-dot; [1,1,2,1] does not (0.9999999999999998)."""
    v = [1.0, 1.0, 2.0, 1.0]
    u = np.array(v) / np.linalg.norm(v)
    assert float(u @ u) != 1.0, "premise: this vector's self-dot is not exactly 1"
    cache = SemanticCache(embedder=ScriptedEmbedder({"a": v, "b": v}), similarity_threshold=1.0)
    cache.store("ns", "a", "R", "m")
    assert cache.lookup("ns", "b") == "R"


def test_reported_similarity_never_exceeds_one():
    v = [1.0, 1.0, 2.0, 1.0]
    cache = SemanticCache(embedder=ScriptedEmbedder({"a": v, "b": v}), similarity_threshold=0.5)
    cache.store("ns", "a", "R", "m")
    assert cache.lookup_detailed("ns", "b").similarity <= 1.0


def test_embeddings_with_huge_magnitudes_are_normalised_not_zeroed():
    """norm([1e200, 1e200]) overflows to inf; the vector silently became zero (hash-only)."""
    big = [1e200, 1e200, 0.0, 0.0]
    cache = SemanticCache(embedder=ScriptedEmbedder({"a": big, "b": big}), similarity_threshold=0.99)
    cache.store("ns", "a", "R", "m")
    assert cache.lookup_detailed("ns", "b").tier == "semantic"


def test_subnormal_magnitudes_survive_too():
    tiny = [1e-300, 1e-300, 0.0, 0.0]
    cache = SemanticCache(embedder=ScriptedEmbedder({"a": tiny, "b": tiny}), similarity_threshold=0.99)
    cache.store("ns", "a", "R", "m")
    assert cache.lookup("ns", "b") == "R"


@pytest.mark.parametrize("bad", [float("inf"), 1e12, MAX_TTL_HOURS + 1])
def test_absurd_ttls_are_rejected_at_construction_not_at_lookup(bad):
    with pytest.raises(ValueError, match="ttl_hours"):
        SemanticCache(embedder=ScriptedEmbedder(), ttl_hours=bad)


def test_the_largest_allowed_ttl_works():
    cache = SemanticCache(embedder=ScriptedEmbedder(), ttl_hours=MAX_TTL_HOURS)
    cache.store("ns", "p", "R", "m")
    assert cache.lookup("ns", "p") == "R"


# ---- store(): the embedding must belong to the prompt ---------------------------------------------------------

def test_store_from_lookup_reuses_the_embedding(make_cache):
    cache, emb = make_cache()
    res = cache.lookup_detailed("ns", "q")
    cache.store("ns", "q", "A", "m", from_lookup=res)
    assert emb.calls == ["q"]


def test_store_from_a_lookup_of_a_different_prompt_is_rejected(make_cache):
    """A mismatched vector makes the stored answer a similarity match for the WRONG questions."""
    cache, _ = make_cache({"cancel": X, "pay": [0, 1.0, 0, 0]})
    res = cache.lookup_detailed("ns", "cancel")
    with pytest.raises(ValueError, match="different prompt"):
        cache.store("ns", "pay", "CANCEL-ANSWER", "m", from_lookup=res)
    assert cache.lookup("ns", "pay") is None and len(cache) == 0


def test_store_from_a_lookup_of_a_different_namespace_is_rejected(make_cache):
    cache, _ = make_cache()
    res = cache.lookup_detailed("one", "q")
    with pytest.raises(ValueError, match="different prompt"):
        cache.store("two", "q", "A", "m", from_lookup=res)


def test_from_lookup_and_embedding_together_are_refused(make_cache):
    cache, _ = make_cache()
    res = cache.lookup_detailed("ns", "q")
    with pytest.raises(ValueError, match="not both"):
        cache.store("ns", "q", "A", "m", from_lookup=res, embedding=X)


def test_whitespace_variants_of_a_prompt_share_a_lookup_token(make_cache):
    cache, emb = make_cache()
    res = cache.lookup_detailed("ns", "how   do I")
    cache.store("ns", "how do I", "A", "m", from_lookup=res)       # same normalised prompt
    assert emb.calls == ["how do I"]


# ---- infrastructure failure policy ------------------------------------------------------------------------------

class FlakyEmbedder(ScriptedEmbedder):
    def embed(self, text):
        raise ConnectionError("embedding service down")


def test_default_policy_propagates_embedder_errors():
    cache = SemanticCache(embedder=FlakyEmbedder())
    with pytest.raises(ConnectionError):
        cache.get_or_compute("ns", "q", lambda p: "A", model="m")


def test_on_error_miss_calls_the_llm_anyway_and_warns():
    cache = SemanticCache(embedder=FlakyEmbedder(), on_error="miss")
    with pytest.warns(RuntimeWarning, match="calling the LLM instead"):
        assert cache.get_or_compute("ns", "q", lambda p: "A", model="m") == "A"


def test_on_error_miss_does_not_swallow_the_callers_own_mistakes():
    cache = SemanticCache(embedder=FlakyEmbedder(), on_error="miss")
    with pytest.raises(ValueError, match="prompt must be"):
        cache.get_or_compute("ns", "   ", lambda p: "A", model="m")


def test_on_error_miss_returns_the_answer_when_only_the_store_fails():
    class BrokenStore(MemoryBackend):
        def upsert(self, *a, **k):
            raise OSError("disk full")

    emb = ScriptedEmbedder()
    cache = SemanticCache(BrokenStore(4), embedder=emb, on_error="miss")
    with pytest.warns(RuntimeWarning, match="uncached"):
        assert cache.get_or_compute("ns", "q", lambda p: "A", model="m") == "A"


def test_on_error_value_is_validated():
    with pytest.raises(ValueError, match="on_error"):
        SemanticCache(embedder=ScriptedEmbedder(), on_error="ignore")  # type: ignore[arg-type]


# ---- decorator ---------------------------------------------------------------------------------------------------------

def test_decorator_accepts_the_prompt_by_keyword(make_cache):
    cache, _ = make_cache()

    @cache.cached(model="m")
    def ask(question: str, temperature: float = 0.0) -> str:
        return f"A:{question}:{temperature}"

    assert ask(question="hi", temperature=0.5) == "A:hi:0.5"
    assert ask("hi") == "A:hi:0.5", "the second call hits the cache keyed on the prompt only"


def test_decorator_refuses_async_functions(make_cache):
    cache, _ = make_cache()

    async def ask(prompt: str) -> str:
        return "A"

    with pytest.raises(TypeError, match="async"):
        cache.cached(model="m")(ask)


def test_decorated_function_without_a_prompt_is_a_clear_error(make_cache):
    cache, _ = make_cache()

    @cache.cached(model="m")
    def ask(prompt: str) -> str:
        return "A"

    with pytest.raises(TypeError, match="needs the prompt"):
        ask()


# ---- unicode ----------------------------------------------------------------------------------------------------------------

def test_non_ascii_text_is_embedded_not_dropped():
    e = HashingEmbedder()
    arabic = e.embed("كيف ألغي اشتراكي")
    assert any(arabic)
    assert float(np.dot(arabic, e.embed("كيف ألغي اشتراكي الآن"))) > float(
        np.dot(arabic, e.embed("ما هي عاصمة أستراليا")))
    assert any(e.embed("如何取消我的订阅"))
    assert any(e.embed("Käse café naïve"))


def test_case_folding_handles_non_ascii_letters():
    e = HashingEmbedder()
    assert e.embed("ÉCOLE") == e.embed("école")


def test_punctuation_and_symbols_alone_still_embed_to_zero():
    assert not any(HashingEmbedder().embed("!!! ... ??? --- ///"))


# ---- pgvector schema -----------------------------------------------------------------------------------------------------------

def test_schema_has_an_hnsw_index_up_to_the_pgvector_limit():
    assert "USING hnsw" in schema_sql(MAX_INDEXED_DIMENSIONS)
    assert f"vector({MAX_INDEXED_DIMENSIONS})" in schema_sql(MAX_INDEXED_DIMENSIONS)


def test_schema_skips_the_vector_index_beyond_the_limit_instead_of_failing_the_ddl():
    sql = schema_sql(3072)                       # text-embedding-3-large
    assert "vector(3072)" in sql and "USING hnsw" not in sql and "no vector index" in sql


def test_index_names_are_derived_from_the_table_so_two_tables_both_get_indexes():
    a, b = schema_sql(8, "cache_a"), schema_sql(8, "cache_b")
    assert "idx_cache_a_embedding" in a and "idx_cache_b_embedding" in b
    assert "idx_sc_" not in a + b


def test_overlong_table_names_are_rejected_to_keep_index_names_under_63_characters():
    schema_sql(8, "t" * 41)
    with pytest.raises(ValueError):
        schema_sql(8, "t" * 42)
    with pytest.raises(ValueError):
        PgVectorBackend(dimension=8, connect=lambda: None, table="t" * 42)


def test_to_pgvector_keeps_eight_significant_digits():
    assert to_pgvector(np.array([1 / 3, 2 / 3])) == "[0.33333333,0.66666667]"


def test_upsert_sql_casts_the_embedding_to_vector():
    from tests.test_backends import FakeCursor, backend_with

    b, conn = backend_with(lambda s, p: FakeCursor())
    b.upsert("ns", "h", "p", vec(1, 0, 0), "r", "m", T0)
    assert "%s::vector" in conn.log[0][0]


def test_ensure_schema_accepts_an_untyped_vector_column():
    from tests.test_backends import FakeCursor, backend_with

    backend_with(lambda s, p: FakeCursor((-1,)))[0].ensure_schema()


# ---- benchmark definitions ---------------------------------------------------------------------------------------------------------

def test_near_miss_and_unrelated_rates_are_reported_separately():
    p = ts.SweepPoint(0.8, n=10, paraphrase_hits=5, paraphrase_wrong=0, near_miss_hits=10,
                      unrelated_hits=0)
    assert p.near_miss_rate == 1.0 and p.unrelated_rate == 0.0
    assert p.false_hit_rate == 0.5, "the combined rate halves the near-miss rate: read the first"


def test_a_threshold_that_never_hits_is_not_a_safe_operating_point():
    pts = [ts.SweepPoint(0.9, 10, 0, 0, 0, 0), ts.SweepPoint(0.5, 10, 3, 0, 0, 0)]
    assert ts.zero_false_hit_point(pts).threshold == 0.5
    assert ts.zero_false_hit_point(pts[:1]) is None


def test_default_hashing_sweep_has_no_safe_operating_point_on_the_bundled_set():
    """Documented in the README: the lexical embedder cannot separate near-misses."""
    pts = ts.sweep(ts.load_pairs(ts.DEFAULT_PAIRS), ts.make_embedder("hashing"))
    assert ts.zero_false_hit_point(pts) is None


def test_warnings_are_not_raised_in_normal_operation(make_cache):
    cache, _ = make_cache()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cache.get_or_compute("ns", "q", lambda p: "A", model="m")
        cache.lookup("ns", "q")
