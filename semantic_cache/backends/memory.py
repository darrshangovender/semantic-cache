"""In-memory numpy backend: the default. No database, no network."""

from __future__ import annotations

import threading
from datetime import datetime, timedelta

import numpy as np

from .base import CacheEntry

_DEAD = -np.inf


class _Shard:
    """One namespace: a growable matrix of unit vectors plus parallel metadata."""

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.vecs = np.zeros((16, dimension))
        self.created = np.full(16, _DEAD)       # epoch seconds; -inf marks a free slot
        self.has_vec = np.zeros(16, dtype=bool)  # False: matchable by hash only
        self.entries: list[CacheEntry | None] = [None] * 16
        self.by_hash: dict[str, int] = {}
        self.free: list[int] = list(range(15, -1, -1))   # pop() hands out the lowest first

    def _grow(self) -> None:
        old = len(self.entries)
        self.vecs = np.vstack([self.vecs, np.zeros((old, self.dimension))])
        self.created = np.concatenate([self.created, np.full(old, _DEAD)])
        self.has_vec = np.concatenate([self.has_vec, np.zeros(old, dtype=bool)])
        self.entries.extend([None] * old)
        self.free.extend(range(2 * old - 1, old - 1, -1))

    def put(self, entry: CacheEntry, embedding: np.ndarray | None) -> None:
        slot = self.by_hash.get(entry.prompt_hash)
        if slot is None:
            if not self.free:
                self._grow()
            slot = self.free.pop()
            self.by_hash[entry.prompt_hash] = slot
        self.entries[slot] = entry
        self.vecs[slot] = embedding if embedding is not None else 0.0
        self.has_vec[slot] = embedding is not None
        self.created[slot] = entry.created_at.timestamp()

    def remove(self, slot: int) -> None:
        entry = self.entries[slot]
        assert entry is not None
        del self.by_hash[entry.prompt_hash]
        self.entries[slot] = None
        self.vecs[slot] = 0.0
        self.has_vec[slot] = False
        self.created[slot] = _DEAD
        self.free.append(slot)

    def live_slots(self) -> list[int]:
        return [i for i, e in enumerate(self.entries) if e is not None]


class MemoryBackend:
    """Thread-safe, process-local cache storage.

    `max_entries` bounds memory: when exceeded, the least recently used entries
    (by `last_hit_at`, then age) are evicted.
    """

    def __init__(
        self, dimension: int, *, max_entries: int | None = None, ttl: timedelta | None = None,
    ) -> None:
        if dimension < 1:
            raise ValueError("dimension must be >= 1")
        if max_entries is not None and max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.dimension = dimension
        self.max_entries = max_entries
        self.ttl = ttl          # lets eviction recognise (and drop first) already-expired entries
        self._shards: dict[str, _Shard] = {}
        self._by_id: dict[int, tuple[str, int]] = {}      # entry id -> (namespace, slot)
        self._next_id = 1
        self._lock = threading.RLock()

    # ---- reads ----

    def get_exact(self, namespace, prompt_hash, min_created_at):
        with self._lock:
            shard = self._shards.get(namespace)
            slot = shard.by_hash.get(prompt_hash) if shard else None
            if slot is None:
                return None
            entry = shard.entries[slot]
            return entry if entry.created_at >= min_created_at else None

    def nearest(self, namespace, embedding, min_created_at):
        with self._lock:
            shard = self._shards.get(namespace)
            if shard is None or not shard.by_hash:
                return None
            sims = shard.vecs @ embedding
            live = shard.has_vec & (shard.created >= min_created_at.timestamp())
            sims = np.where(live, sims, _DEAD)
            best = int(np.argmax(sims))        # ties resolve to the lowest slot: deterministic
            if sims[best] == _DEAD:
                return None
            return shard.entries[best], float(sims[best])

    # ---- writes ----

    def upsert(self, namespace, prompt_hash, prompt, embedding, response, model, now):
        if embedding is not None and embedding.shape != (self.dimension,):
            raise ValueError(
                f"embedding has shape {embedding.shape}, backend dimension is {self.dimension}"
            )
        with self._lock:
            shard = self._shards.setdefault(namespace, _Shard(self.dimension))
            slot = shard.by_hash.get(prompt_hash)
            if slot is not None:
                old = shard.entries[slot]
                entry = CacheEntry(
                    id=old.id, namespace=namespace, prompt_hash=prompt_hash, prompt=prompt,
                    response=response, model=model, created_at=now, last_hit_at=now,
                    hit_count=old.hit_count,
                )
            else:
                entry = CacheEntry(
                    id=self._next_id, namespace=namespace, prompt_hash=prompt_hash,
                    prompt=prompt, response=response, model=model, created_at=now,
                    last_hit_at=now,
                )
                self._next_id += 1
            shard.put(entry, embedding)
            self._by_id[entry.id] = (namespace, shard.by_hash[prompt_hash])
            self._evict_if_needed(keep=entry.id, now=now)

    def record_hit(self, entry_id, now):
        with self._lock:
            loc = self._by_id.get(entry_id)
            if loc is None:
                return
            entry = self._shards[loc[0]].entries[loc[1]]
            entry.hit_count += 1
            entry.last_hit_at = now

    def invalidate(self, namespace):
        with self._lock:
            shard = self._shards.pop(namespace, None)
            if shard is None:
                return 0
            n = len(shard.by_hash)
            for slot in shard.live_slots():
                self._by_id.pop(shard.entries[slot].id, None)
            return n

    def purge_expired(self, min_created_at):
        removed = 0
        with self._lock:
            for shard in self._shards.values():
                for slot in shard.live_slots():
                    entry = shard.entries[slot]
                    if entry.created_at < min_created_at:
                        self._by_id.pop(entry.id, None)
                        shard.remove(slot)
                        removed += 1
        return removed

    def count(self, namespace=None):
        with self._lock:
            if namespace is not None:
                shard = self._shards.get(namespace)
                return len(shard.by_hash) if shard else 0
            return sum(len(s.by_hash) for s in self._shards.values())

    # ---- internals ----

    def _evict_if_needed(self, keep: int, now: datetime) -> None:
        """Over capacity: drop expired entries first, then the least recently used.

        A re-stored entry counts as freshly used (upsert sets last_hit_at), so it is not the
        first to go; an entry that is already past its TTL is evicted before any live one.
        """
        if self.max_entries is None:
            return
        cutoff = (now - self.ttl) if self.ttl is not None else None
        while self.count() > self.max_entries:
            victim = min(
                (
                    (cutoff is None or e.created_at >= cutoff, e.last_hit_at, e.created_at, e.id,
                     ns, slot)
                    for ns, sh in self._shards.items()
                    for slot in sh.live_slots()
                    for e in [sh.entries[slot]]
                    if e.id != keep
                ),
                default=None,
            )
            if victim is None:
                return
            _, _, _, entry_id, ns, slot = victim
            self._by_id.pop(entry_id, None)
            self._shards[ns].remove(slot)
