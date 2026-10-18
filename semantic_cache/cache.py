"""SemanticCache: exact-hash tier, then nearest-neighbour tier, per-namespace.

  - Tier 1: SHA-256 of the whitespace-normalised prompt. No embedding is computed.
  - Tier 2: cosine similarity against stored prompts in the same namespace; a hit
    needs similarity >= threshold.
  - TTL is enforced on read; `purge_expired()` deletes expired rows on demand.
  - A miss embeds the prompt ONCE: `lookup_detailed()` returns the vector and
    `store(..., embedding=)` / `get_or_compute()` / `@cached` reuse it.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import math
import threading
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import numpy as np

from .backends import Backend, MemoryBackend, PgVectorBackend
from .embeddings import Embedder, HashingEmbedder

#: Larger TTLs overflow datetime arithmetic at lookup time; reject them at construction.
MAX_TTL_HOURS = 24 * 365 * 100


def normalise_prompt(prompt: str) -> str:
    """Collapse runs of whitespace and strip. Case and punctuation are preserved."""
    return " ".join(prompt.split())


def _hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _unit(v: np.ndarray) -> np.ndarray:
    """L2-normalise without overflow: scale by the largest magnitude first (1e200 squared is inf).
    A zero vector stays zero (it can match by hash only)."""
    peak = float(np.max(np.abs(v))) if v.size else 0.0
    if peak == 0.0:
        return v
    v = v / peak
    return v / float(np.linalg.norm(v))


@dataclass(frozen=True)
class Lookup:
    """Outcome of a lookup, including the embedding so a miss can be stored without re-embedding."""

    response: str | None
    tier: Literal["exact", "semantic"] | None = None
    similarity: float | None = None          # 1.0 for an exact hit
    matched_prompt: str | None = None
    embedding: np.ndarray | None = None      # None if no embedding was needed (exact hit)
    namespace: str | None = None             # which lookup this came from (checked by `store`)
    prompt_hash: str | None = None

    @property
    def hit(self) -> bool:
        return self.response is not None


class SemanticCache:
    """Cache LLM responses by exact text first, then by embedding similarity.

    `backend` may be a `Backend`, a Postgres DSN string (uses `PgVectorBackend`) or
    None (in-memory numpy). The default embedder is the offline, LEXICAL
    `HashingEmbedder`: pass a real embedding model for semantic matching.
    """

    def __init__(
        self,
        backend: Backend | str | None = None,
        *,
        embedder: Embedder | None = None,
        similarity_threshold: float = 0.95,
        ttl_hours: float = 168,
        clock: Callable[[], datetime] | None = None,
        max_entries: int | None = None,
        on_error: Literal["raise", "miss"] = "raise",
    ) -> None:
        if on_error not in ("raise", "miss"):
            raise ValueError("on_error must be 'raise' or 'miss'")
        self.on_error = on_error
        if not isinstance(similarity_threshold, (int, float)) or not (
            0 <= similarity_threshold <= 1
        ):
            raise ValueError("similarity_threshold must be between 0 and 1")
        if (not isinstance(ttl_hours, (int, float)) or math.isnan(ttl_hours) or ttl_hours <= 0
                or ttl_hours > MAX_TTL_HOURS):
            raise ValueError(f"ttl_hours must be > 0 and at most {MAX_TTL_HOURS} (about 100 years)")
        self.embedder: Embedder = embedder if embedder is not None else HashingEmbedder()
        dim = self.embedder.dimension
        if not isinstance(dim, int) or dim < 1:
            raise ValueError("embedder.dimension must be a positive integer")
        if backend is None:
            backend = MemoryBackend(dim, max_entries=max_entries, ttl=timedelta(hours=ttl_hours))
        elif isinstance(backend, str):
            backend = PgVectorBackend(backend, dimension=dim)
        elif max_entries is not None:
            raise ValueError("max_entries only applies to the default in-memory backend")
        backend_dim = getattr(backend, "dimension", dim)
        if backend_dim != dim:
            raise ValueError(
                f"embedder dimension {dim} does not match backend dimension {backend_dim}"
            )
        self.backend = backend
        self.similarity_threshold = float(similarity_threshold)
        self.ttl = timedelta(hours=ttl_hours)
        self._clock = clock or (lambda: datetime.now(UTC))
        self._lock = threading.Lock()
        self._stats = {"exact_hits": 0, "semantic_hits": 0, "misses": 0, "embed_calls": 0}

    # ---- internals ----

    def _now(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None:
            raise ValueError("clock() must return a timezone-aware datetime")
        return now

    def _bump(self, key: str) -> None:
        with self._lock:
            self._stats[key] += 1

    @staticmethod
    def _check(namespace: str, prompt: str) -> str:
        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError("namespace must be a non-empty string")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        return normalise_prompt(prompt)

    def _embed(self, text: str) -> np.ndarray:
        """Embed once, validate, L2-normalise. A zero vector stays zero (hash-tier only)."""
        self._bump("embed_calls")
        raw = np.asarray(self.embedder.embed(text), dtype=float)
        if raw.shape != (self.embedder.dimension,):
            raise ValueError(
                f"embedder returned shape {raw.shape}, expected ({self.embedder.dimension},)"
            )
        if not np.all(np.isfinite(raw)):
            raise ValueError("embedder returned NaN or infinite values")
        return _unit(raw)

    def _coerce_embedding(self, embedding: Sequence[float] | np.ndarray) -> np.ndarray:
        raw = np.asarray(embedding, dtype=float)
        if raw.shape != (self.embedder.dimension,) or not np.all(np.isfinite(raw)):
            raise ValueError("embedding has the wrong shape or non-finite values")
        return _unit(raw)

    # ---- lookup / store ----

    def lookup_detailed(self, namespace: str, prompt: str) -> Lookup:
        """Look up a prompt. On an exact miss the prompt is embedded exactly once."""
        text = self._check(namespace, prompt)
        now = self._now()
        cutoff = now - self.ttl

        entry = self.backend.get_exact(namespace, _hash(text), cutoff)
        if entry is not None:
            self.backend.record_hit(entry.id, now)
            self._bump("exact_hits")
            return Lookup(entry.response, "exact", 1.0, entry.prompt,
                          namespace=namespace, prompt_hash=_hash(text))

        emb = self._embed(text)
        found = self.backend.nearest(namespace, emb, cutoff) if np.any(emb) else None
        # 1e-9 absorbs float rounding: identical vectors can score 0.9999999999999999.
        if found is not None and found[1] >= self.similarity_threshold - 1e-9:
            entry, sim = found
            self.backend.record_hit(entry.id, now)
            self._bump("semantic_hits")
            return Lookup(entry.response, "semantic", min(sim, 1.0), entry.prompt, emb,
                          namespace=namespace, prompt_hash=_hash(text))

        self._bump("misses")
        return Lookup(None, embedding=emb, namespace=namespace, prompt_hash=_hash(text))

    def lookup(self, namespace: str, prompt: str) -> str | None:
        """Return the cached response (exact or near) or None. Never calls an LLM."""
        return self.lookup_detailed(namespace, prompt).response

    def store(
        self, namespace: str, prompt: str, response: str, model: str,
        *, from_lookup: Lookup | None = None,
        embedding: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        """Insert or replace the entry for this prompt (resets its TTL clock).

        Pass `from_lookup=` (the `Lookup` returned for THIS namespace and prompt) to reuse its
        embedding instead of embedding again; a lookup for a different prompt is rejected.
        `embedding=` takes a raw vector and is NOT checked against the prompt: a vector that
        belongs to another text makes this prompt a similarity match for that text's queries.
        """
        if from_lookup is not None and embedding is not None:
            raise ValueError("pass from_lookup or embedding, not both")
        text = self._check(namespace, prompt)
        if not isinstance(response, str):
            raise TypeError(f"response must be a str, got {type(response).__name__}")
        if not isinstance(model, str) or not model:
            raise ValueError("model must be a non-empty string")
        if from_lookup is not None:
            if from_lookup.namespace != namespace or from_lookup.prompt_hash != _hash(text):
                raise ValueError("from_lookup is the result of a lookup for a different prompt")
            embedding = from_lookup.embedding
        emb = self._embed(text) if embedding is None else self._coerce_embedding(embedding)
        self.backend.upsert(
            namespace, _hash(text), text, emb if np.any(emb) else None, response, model,
            self._now(),
        )

    def get_or_compute(
        self, namespace: str, prompt: str, compute: Callable[[str], str], *, model: str,
    ) -> str:
        """Return a cached response or call `compute(prompt)`, store and return it."""
        try:
            res = self.lookup_detailed(namespace, prompt)
        except (ValueError, TypeError):
            raise                          # the caller's mistake, not an infrastructure failure
        except Exception as e:
            if self.on_error != "miss":
                raise
            warnings.warn(f"semantic-cache lookup failed, calling the LLM instead: {e!r}",
                          RuntimeWarning, stacklevel=2)
            return compute(prompt)
        if res.hit:
            return res.response  # type: ignore[return-value]
        result = compute(prompt)
        try:
            self.store(namespace, prompt, result, model, from_lookup=res)
        except (ValueError, TypeError):
            raise
        except Exception as e:
            if self.on_error != "miss":
                raise
            warnings.warn(f"semantic-cache store failed, returning the answer uncached: {e!r}",
                          RuntimeWarning, stacklevel=2)
        return result

    def cached(self, *, model: str, namespace: str = "default") -> Callable:
        """Decorator for a function whose FIRST positional argument is the prompt.

        Only the prompt forms the cache key: other arguments (temperature, system
        prompt, ...) are passed through on a miss but are not part of the key.
        """
        def decorator(fn: Callable) -> Callable:
            if inspect.iscoroutinefunction(fn):
                raise TypeError(
                    "cached() does not support async functions: it would cache the coroutine "
                    "object. Use get_or_compute() inside your coroutine instead."
                )
            first = next(iter(inspect.signature(fn).parameters), None)

            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any):
                # The prompt is the first parameter, given positionally or by its own name.
                if args:
                    prompt, rest, kw = args[0], args[1:], kwargs
                elif first is not None and first in kwargs:
                    prompt, rest = kwargs[first], ()
                    kw = {k: v for k, v in kwargs.items() if k != first}
                else:
                    raise TypeError(f"{fn.__name__}() needs the prompt as its first argument")
                return self.get_or_compute(
                    namespace, prompt, lambda p: fn(p, *rest, **kw), model=model,
                )
            return wrapper
        return decorator

    # ---- maintenance ----

    def invalidate(self, namespace: str) -> int:
        """Delete every entry in a namespace. Returns the number deleted."""
        return self.backend.invalidate(namespace)

    def purge_expired(self) -> int:
        """Delete entries older than the TTL. Returns the number deleted."""
        return self.backend.purge_expired(self._now() - self.ttl)

    def __len__(self) -> int:
        return self.backend.count()

    def size(self, namespace: str | None = None) -> int:
        return self.backend.count(namespace)

    def stats(self) -> dict[str, float]:
        """Counters since construction (this process only)."""
        with self._lock:
            s = dict(self._stats)
        lookups = s["exact_hits"] + s["semantic_hits"] + s["misses"]
        s["lookups"] = lookups
        s["hit_rate"] = (s["exact_hits"] + s["semantic_hits"]) / lookups if lookups else 0.0
        return s
