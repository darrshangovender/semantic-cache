"""Shared fakes: a scripted embedder with exactly-known cosines, a counting wrapper, a clock."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pytest

from semantic_cache import SemanticCache
from semantic_cache.cache import normalise_prompt


class ScriptedEmbedder:
    """Maps text to fixed vectors so tests can state the cosine they expect.

    Unknown text gets a unit vector along axis 3, orthogonal to the scripted ones.
    """

    dimension = 4

    def __init__(self, table: dict[str, list[float]] | None = None) -> None:
        self.table = {normalise_prompt(k): v for k, v in (table or {}).items()}
        self.calls: list[str] = []

    def embed(self, text: str) -> list[float]:
        self.calls.append(text)
        return list(self.table.get(text, [0.0, 0.0, 0.0, 1.0]))


def unit_at_angle(degrees: float) -> list[float]:
    """Vector in the xy-plane at an angle from the x axis: cosine to [1,0,0,0] = cos(angle)."""
    r = math.radians(degrees)
    return [math.cos(r), math.sin(r), 0.0, 0.0]


class FakeClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kw) -> None:
        self.now += timedelta(**kw)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def make_cache(clock):
    def build(table=None, **kw) -> tuple[SemanticCache, ScriptedEmbedder]:
        emb = ScriptedEmbedder(table)
        kw.setdefault("similarity_threshold", 0.9)
        kw.setdefault("ttl_hours", 24)
        return SemanticCache(embedder=emb, clock=clock, **kw), emb
    return build
