"""Storage contract shared by the in-memory and pgvector backends."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

import numpy as np


@dataclass
class CacheEntry:
    id: int
    namespace: str
    prompt_hash: str
    prompt: str
    response: str
    model: str
    created_at: datetime
    last_hit_at: datetime
    hit_count: int = 0


class Backend(Protocol):
    """What `SemanticCache` needs from storage.

    Embeddings arrive L2-normalised (or `None` for text with no features, which
    can be matched by hash but never by similarity). Similarity is cosine.
    `min_created_at` is the TTL cut-off: older rows must be invisible.
    """

    def get_exact(
        self, namespace: str, prompt_hash: str, min_created_at: datetime,
    ) -> CacheEntry | None: ...

    def nearest(
        self, namespace: str, embedding: np.ndarray, min_created_at: datetime,
    ) -> tuple[CacheEntry, float] | None: ...

    def upsert(
        self, namespace: str, prompt_hash: str, prompt: str, embedding: np.ndarray | None,
        response: str, model: str, now: datetime,
    ) -> None: ...

    def record_hit(self, entry_id: int, now: datetime) -> None: ...

    def invalidate(self, namespace: str) -> int: ...

    def purge_expired(self, min_created_at: datetime) -> int: ...

    def count(self, namespace: str | None = None) -> int: ...
