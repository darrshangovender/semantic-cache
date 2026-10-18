"""Lookup latency of the in-memory backend at several cache sizes.

    python benchmarks/latency.py

Wall-clock numbers depend on the machine, the load on it and the numpy build, so
the output prints the platform. Entries are random word strings from a fixed
vocabulary (seeded), embedded with the offline HashingEmbedder (dimension 512).
Three costs are timed separately because they have different owners:

  exact-hit     hash lookup only (no embedding)
  embed         HashingEmbedder.embed alone (replace this with your model's latency)
  nearest       the backend's cosine scan over N stored vectors
"""

from __future__ import annotations

import platform
import random
import statistics
import time
from datetime import UTC, datetime, timedelta

import numpy as np

from semantic_cache import HashingEmbedder, SemanticCache

VOCAB = [f"{a}{b}" for a in ("bill", "plan", "user", "team", "data", "file", "sync", "auth",
                              "mail", "chat", "view", "edit", "role", "tool", "task", "page")
         for b in ("ing", "ment", "able", "log", "set", "map")]
SIZES = (100, 1_000, 10_000)
REPEATS = 200


def _text(rng: random.Random) -> str:
    return " ".join(rng.choice(VOCAB) for _ in range(rng.randint(5, 12)))


def _time_us(fn, repeats: int = REPEATS) -> tuple[float, float]:
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e6)
    samples.sort()
    return statistics.median(samples), samples[int(0.95 * (len(samples) - 1))]


def _run_size(n: int) -> dict:
    rng = random.Random(0)
    emb = HashingEmbedder()
    cache = SemanticCache(embedder=emb, similarity_threshold=0.99)
    texts = [_text(rng) + f" #{i}" for i in range(n)]
    for t in texts:
        cache.store("ns", t, "answer", "m")
    probe_hit = texts[n // 2]
    probe_vec = np.asarray(emb.embed(_text(random.Random(1))))
    cutoff = datetime.now(UTC) - timedelta(hours=1)
    return {
        "entries": n,
        "exact_hit_us": _time_us(lambda: cache.lookup("ns", probe_hit)),
        "embed_us": _time_us(lambda: emb.embed(probe_hit)),
        "nearest_us": _time_us(lambda: cache.backend.nearest("ns", probe_vec, cutoff)),
    }


def run(sizes=SIZES) -> list[dict]:
    return [_run_size(n) for n in sizes]


def main() -> int:
    print(f"python {platform.python_version()} numpy {np.__version__} on {platform.platform()}")
    print(f"median / p95 in microseconds over {REPEATS} calls\n")
    print("| entries | exact hit | embed (hashing) | nearest scan |")
    print("|---|---|---|---|")
    for r in run():
        keys = ("exact_hit_us", "embed_us", "nearest_us")
        cells = [f"{r[k][0]:,.0f} / {r[k][1]:,.0f}" for k in keys]
        print(f"| {r['entries']:,} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
