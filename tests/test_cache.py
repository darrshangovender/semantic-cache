"""SemanticCache behaviour against the in-memory backend (no database, no network)."""

from __future__ import annotations

import threading

import pytest

from semantic_cache import HashingEmbedder, SemanticCache
from semantic_cache.cache import _hash
from tests.conftest import ScriptedEmbedder, unit_at_angle

X = [1.0, 0.0, 0.0, 0.0]


# ---- construction and validation ------------------------------------------------

@pytest.mark.parametrize("bad", [-0.1, 1.5, float("nan"), "0.9", None])
def test_threshold_must_be_a_number_between_0_and_1(bad):
    with pytest.raises(ValueError, match="similarity_threshold"):
        SemanticCache(similarity_threshold=bad, embedder=ScriptedEmbedder())


@pytest.mark.parametrize("ok", [0, 0.0, 0.95, 1, 1.0])
def test_threshold_edges_accepted(ok):
    cache = SemanticCache(similarity_threshold=ok, embedder=ScriptedEmbedder())
    assert cache.similarity_threshold == ok


@pytest.mark.parametrize("bad", [0, -1, float("nan"), "24"])
def test_ttl_must_be_positive(bad):
    with pytest.raises(ValueError, match="ttl_hours"):
        SemanticCache(ttl_hours=bad, embedder=ScriptedEmbedder())


def test_default_embedder_is_the_offline_hashing_embedder():
    assert isinstance(SemanticCache().embedder, HashingEmbedder)


def test_backend_dimension_must_match_embedder():
    from semantic_cache import MemoryBackend

    with pytest.raises(ValueError, match="does not match"):
        SemanticCache(MemoryBackend(8), embedder=ScriptedEmbedder())


def test_max_entries_only_for_the_default_backend():
    from semantic_cache import MemoryBackend

    with pytest.raises(ValueError, match="max_entries"):
        SemanticCache(MemoryBackend(4), embedder=ScriptedEmbedder(), max_entries=5)


@pytest.mark.parametrize("namespace,prompt", [("", "p"), ("  ", "p"), ("ns", ""), ("ns", "   ")])
def test_blank_namespace_or_prompt_rejected(make_cache, namespace, prompt):
    cache, _ = make_cache()
    with pytest.raises(ValueError):
        cache.lookup(namespace, prompt)
    with pytest.raises(ValueError):
        cache.store(namespace, prompt, "r", "m")


def test_non_string_inputs_rejected(make_cache):
    cache, _ = make_cache()
    with pytest.raises(ValueError):
        cache.lookup("ns", 123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="response must be a str"):
        cache.store("ns", "p", {"not": "a string"}, "m")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="model"):
        cache.store("ns", "p", "r", "")


def test_embedder_returning_wrong_dimension_or_nan_is_rejected(make_cache):
    cache, emb = make_cache({"short": [1.0, 0.0]})
    with pytest.raises(ValueError, match="shape"):
        cache.store("ns", "short", "r", "m")
    emb.table["nan"] = [float("nan"), 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="NaN"):
        cache.store("ns", "nan", "r", "m")


def test_naive_clock_is_rejected():
    from datetime import datetime

    cache = SemanticCache(embedder=ScriptedEmbedder(), clock=lambda: datetime(2026, 1, 1))
    with pytest.raises(ValueError, match="timezone-aware"):
        cache.lookup("ns", "p")


# ---- exact tier -------------------------------------------------------------------

def test_exact_hit_returns_response_and_never_embeds(make_cache):
    cache, emb = make_cache({"hello": X})
    cache.store("ns", "hello", "R", "m")
    emb.calls.clear()
    res = cache.lookup_detailed("ns", "hello")
    assert (res.response, res.tier, res.similarity) == ("R", "exact", 1.0)
    assert res.matched_prompt == "hello" and res.embedding is None and res.hit
    assert emb.calls == [], "an exact hit must not pay for an embedding"


def test_exact_match_ignores_whitespace_differences(make_cache):
    cache, emb = make_cache()
    cache.store("ns", "how   do I\tcancel? ", "R", "m")
    emb.calls.clear()
    assert cache.lookup("ns", "  how do I cancel?\n") == "R"
    assert emb.calls == []


def test_exact_match_is_case_and_punctuation_sensitive(make_cache):
    cache, _ = make_cache({"Hello": X, "hello": unit_at_angle(90), "Hello!": unit_at_angle(90)})
    cache.store("ns", "Hello", "R", "m")
    assert cache.lookup_detailed("ns", "hello").tier is None
    assert cache.lookup_detailed("ns", "Hello!").tier is None


def test_store_replaces_response_without_growing(make_cache):
    cache, _ = make_cache()
    cache.store("ns", "p", "old", "m")
    cache.store("ns", "p", "new", "m2")
    assert cache.lookup("ns", "p") == "new"
    assert len(cache) == 1


def test_overwrite_keeps_the_hit_count(make_cache, clock):
    cache, _ = make_cache()
    cache.store("ns", "p", "old", "m")
    cache.lookup("ns", "p")
    cache.lookup("ns", "p")
    cache.store("ns", "p", "new", "m")
    entry = cache.backend.get_exact("ns", _hash("p"), clock.now - cache.ttl)
    assert entry.hit_count == 2 and entry.response == "new"


# ---- semantic tier ---------------------------------------------------------------

def test_semantic_hit_when_similarity_clears_threshold(make_cache):
    table = {"stored": X, "query": unit_at_angle(10)}   # cos 10deg = 0.985
    cache, _ = make_cache(table, similarity_threshold=0.95)
    cache.store("ns", "stored", "R", "m")
    res = cache.lookup_detailed("ns", "query")
    assert res.tier == "semantic" and res.response == "R"
    assert res.similarity == pytest.approx(0.9848, abs=1e-4)
    assert res.matched_prompt == "stored"


def test_miss_when_similarity_is_below_threshold(make_cache):
    table = {"stored": X, "query": unit_at_angle(30)}   # cos 30deg = 0.866
    cache, _ = make_cache(table, similarity_threshold=0.9)
    cache.store("ns", "stored", "R", "m")
    assert cache.lookup("ns", "query") is None


def test_similarity_exactly_at_threshold_is_a_hit(make_cache):
    table = {"stored": X, "query": unit_at_angle(60)}   # cos 60deg = 0.5
    cache, _ = make_cache(table, similarity_threshold=0.5)
    cache.store("ns", "stored", "R", "m")
    assert cache.lookup("ns", "query") == "R"


def test_threshold_one_still_matches_identical_vectors_despite_rounding(make_cache):
    cache, _ = make_cache({"a": [3.0, 4.0, 0.0, 0.0], "b": [3.0, 4.0, 0.0, 0.0]},
                          similarity_threshold=1.0)
    cache.store("ns", "a", "R", "m")
    assert cache.lookup("ns", "b") == "R"


def test_threshold_zero_returns_the_nearest_entry_whatever_it_is(make_cache):
    cache, _ = make_cache({"stored": X, "query": unit_at_angle(80)}, similarity_threshold=0.0)
    cache.store("ns", "stored", "R", "m")
    assert cache.lookup("ns", "query") == "R"


def test_nearest_of_several_wins(make_cache):
    table = {"far": unit_at_angle(60), "near": unit_at_angle(5), "mid": unit_at_angle(30),
             "q": X}
    cache, _ = make_cache(table, similarity_threshold=0.5)
    for p in ("far", "near", "mid"):
        cache.store("ns", p, p.upper(), "m")
    assert cache.lookup("ns", "q") == "NEAR"


def test_exact_tier_beats_a_closer_semantic_neighbour(make_cache):
    cache, _ = make_cache({"a": X, "b": X})
    cache.store("ns", "a", "A", "m")
    cache.store("ns", "b", "B", "m")
    assert cache.lookup_detailed("ns", "a").tier == "exact"
    assert cache.lookup("ns", "b") == "B"


def test_zero_vector_prompts_match_by_hash_only():
    cache = SemanticCache(embedder=HashingEmbedder(), similarity_threshold=0.0)
    cache.store("ns", "how do I", "R1", "m")             # only stopwords: zero vector
    assert cache.lookup("ns", "how do I") == "R1"        # exact tier works
    assert cache.lookup("ns", "what is it") is None      # never a similarity match
    cache.store("ns", "cancel subscription", "R2", "m")
    assert cache.lookup("ns", "how do I") == "R1"
    assert cache.lookup("ns", "do you") is None


# ---- namespaces, TTL, invalidation -------------------------------------------------

def test_namespaces_do_not_leak_exact_or_semantic(make_cache):
    cache, _ = make_cache({"a": X, "b": X}, similarity_threshold=0.5)
    cache.store("one", "a", "R", "m")
    assert cache.lookup("two", "a") is None
    assert cache.lookup("two", "b") is None


def test_ttl_boundary_exact_and_semantic(make_cache, clock):
    cache, _ = make_cache({"stored": X, "query": unit_at_angle(5)}, ttl_hours=2)
    cache.store("ns", "stored", "R", "m")
    clock.advance(hours=2)                       # exactly at the TTL: still valid
    assert cache.lookup("ns", "stored") == "R"
    assert cache.lookup("ns", "query") == "R"
    clock.advance(seconds=1)                     # one second past
    assert cache.lookup("ns", "stored") is None
    assert cache.lookup("ns", "query") is None


def test_expired_entry_is_replaced_by_a_fresh_store(make_cache, clock):
    cache, _ = make_cache(ttl_hours=1)
    cache.store("ns", "p", "old", "m")
    clock.advance(hours=3)
    assert cache.lookup("ns", "p") is None
    cache.store("ns", "p", "new", "m")
    assert cache.lookup("ns", "p") == "new"
    assert len(cache) == 1


def test_expired_rows_stay_until_purged_then_go(make_cache, clock):
    cache, _ = make_cache(ttl_hours=1)
    for i in range(5):
        cache.store("ns", f"old{i}", "r", "m")
    clock.advance(minutes=50)
    cache.store("ns", "fresh", "r", "m")
    clock.advance(minutes=20)                    # old: 70 min (expired), fresh: 20 min
    assert len(cache) == 6
    assert cache.purge_expired() == 5
    assert len(cache) == 1 and cache.lookup("ns", "fresh") == "r"
    assert cache.purge_expired() == 0


def test_invalidate_only_touches_its_namespace(make_cache):
    cache, _ = make_cache()
    for i in range(3):
        cache.store("a", f"p{i}", "r", "m")
    cache.store("b", "p0", "r", "m")
    assert cache.invalidate("a") == 3
    assert cache.invalidate("a") == 0
    assert cache.size("a") == 0 and cache.size("b") == 1 and len(cache) == 1
    assert cache.lookup("b", "p0") == "r"


# ---- the double-embed regression ---------------------------------------------------

def test_a_miss_through_get_or_compute_embeds_exactly_once(make_cache):
    """lookup() embedded the prompt and store() embedded the identical prompt again."""
    cache, emb = make_cache()
    out = cache.get_or_compute("ns", "question", lambda p: "ANSWER", model="m")
    assert out == "ANSWER"
    assert emb.calls == ["question"]
    assert cache.stats()["embed_calls"] == 1


def test_decorator_miss_embeds_once_and_hit_embeds_never(make_cache):
    cache, emb = make_cache()
    calls = []

    @cache.cached(model="m", namespace="ns")
    def ask(prompt: str) -> str:
        calls.append(prompt)
        return "A"

    ask("question")
    assert emb.calls == ["question"]
    ask("question")
    assert emb.calls == ["question"] and calls == ["question"]


def test_manual_lookup_then_store_can_reuse_the_embedding(make_cache):
    cache, emb = make_cache()
    res = cache.lookup_detailed("ns", "question")
    assert not res.hit and res.embedding is not None
    cache.store("ns", "question", "A", "m", embedding=res.embedding)
    assert emb.calls == ["question"]


def test_store_without_an_embedding_embeds_once(make_cache):
    cache, emb = make_cache()
    cache.store("ns", "question", "A", "m")
    assert emb.calls == ["question"]


def test_supplied_embedding_must_have_the_right_shape(make_cache):
    cache, _ = make_cache()
    with pytest.raises(ValueError, match="wrong shape"):
        cache.store("ns", "p", "r", "m", embedding=[1.0, 2.0])


# ---- decorator and compute paths ---------------------------------------------------

def test_decorator_caches_and_preserves_metadata(make_cache):
    cache, _ = make_cache()

    @cache.cached(model="m", namespace="ns")
    def ask(prompt: str, suffix: str = "") -> str:
        """Docstring kept."""
        return "A" + suffix

    assert ask.__name__ == "ask" and ask.__doc__ == "Docstring kept."
    assert ask("q", suffix="!") == "A!"
    assert ask("q", suffix="?") == "A!", "only the prompt is part of the key (documented)"


def test_compute_error_stores_nothing(make_cache):
    cache, _ = make_cache()

    def boom(_p):
        raise RuntimeError("llm down")

    with pytest.raises(RuntimeError, match="llm down"):
        cache.get_or_compute("ns", "p", boom, model="m")
    assert len(cache) == 0
    assert cache.get_or_compute("ns", "p", lambda p: "ok", model="m") == "ok"


def test_compute_returning_non_string_is_a_type_error(make_cache):
    cache, _ = make_cache()
    with pytest.raises(TypeError, match="response must be a str"):
        cache.get_or_compute("ns", "p", lambda p: None, model="m")  # type: ignore[arg-type, return-value]
    assert len(cache) == 0


# ---- stats ---------------------------------------------------------------------------

def test_stats_count_each_tier(make_cache):
    cache, _ = make_cache({"a": X, "b": unit_at_angle(5), "c": unit_at_angle(90)})
    cache.store("ns", "a", "R", "m")
    cache.lookup("ns", "a")        # exact
    cache.lookup("ns", "b")        # semantic
    cache.lookup("ns", "c")        # miss
    s = cache.stats()
    assert (s["exact_hits"], s["semantic_hits"], s["misses"], s["lookups"]) == (1, 1, 1, 3)
    assert s["hit_rate"] == pytest.approx(2 / 3)


def test_stats_with_no_lookups_has_zero_hit_rate(make_cache):
    assert make_cache()[0].stats()["hit_rate"] == 0.0


def test_hit_bookkeeping_is_recorded_on_the_entry(make_cache, clock):
    cache, _ = make_cache()
    cache.store("ns", "p", "r", "m")
    clock.advance(minutes=5)
    cache.lookup("ns", "p")
    entry = cache.backend.get_exact("ns", _hash("p"), clock.now - cache.ttl)
    assert entry.hit_count == 1 and entry.last_hit_at == clock.now


# ---- eviction and growth -------------------------------------------------------------

def test_max_entries_evicts_the_least_recently_used(clock):
    emb = ScriptedEmbedder({
        "a": [1.0, 0, 0, 0], "b": [0, 1.0, 0, 0], "c": [0, 0, 1.0, 0], "d": [0, 0, 0, 1.0],
    })
    cache = SemanticCache(embedder=emb, clock=clock, max_entries=3)
    for p in ("a", "b", "c"):
        cache.store("ns", p, p.upper(), "m")
        clock.advance(seconds=1)
    cache.lookup("ns", "a")                      # refresh a
    clock.advance(seconds=1)
    cache.store("ns", "d", "D", "m")             # evicts b (oldest untouched)
    assert len(cache) == 3
    assert cache.lookup("ns", "b") is None
    assert {cache.lookup("ns", p) for p in ("a", "c", "d")} == {"A", "C", "D"}


def test_max_entries_never_evicts_the_entry_just_written(clock):
    cache = SemanticCache(embedder=ScriptedEmbedder(), clock=clock, max_entries=1)
    cache.store("ns", "a", "A", "m")
    cache.store("ns", "b", "B", "m")
    assert len(cache) == 1 and cache.lookup("ns", "b") == "B"


def test_many_entries_grow_the_matrix_and_all_stay_retrievable():
    cache = SemanticCache(embedder=HashingEmbedder(), similarity_threshold=0.99)
    prompts = [f"widget{i} gadget{i * 7} sprocket{i * 13}" for i in range(150)]
    for p in prompts:
        cache.store("ns", p, p.upper(), "m")
    assert len(cache) == 150
    assert all(cache.lookup("ns", p) == p.upper() for p in prompts)


def test_slots_are_reused_after_purge_and_invalidate(clock):
    cache = SemanticCache(embedder=HashingEmbedder(), clock=clock, ttl_hours=1,
                          similarity_threshold=0.99)
    for i in range(40):
        cache.store("ns", f"alpha{i} beta{i}", "old", "m")
    clock.advance(hours=2)
    assert cache.purge_expired() == 40
    for i in range(40):
        cache.store("ns", f"gamma{i} delta{i}", "new", "m")
    assert len(cache) == 40
    assert cache.lookup("ns", "gamma7 delta7") == "new"
    assert cache.lookup("ns", "alpha7 beta7") is None


# ---- concurrency -----------------------------------------------------------------------

def test_concurrent_stores_and_lookups_are_consistent():
    cache = SemanticCache(embedder=HashingEmbedder(), similarity_threshold=0.99)
    errors = []

    def worker(k: int) -> None:
        try:
            for i in range(25):
                p = f"worker{k} item{i} widget"
                cache.store("ns", p, f"{k}-{i}", "m")
                assert cache.lookup("ns", p) == f"{k}-{i}"
        except Exception as e:  # pragma: no cover - only on failure
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(cache) == 200
    assert cache.stats()["exact_hits"] == 200
