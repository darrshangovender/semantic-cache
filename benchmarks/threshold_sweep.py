"""Hit rate AND false-hit rate across similarity thresholds, on a labelled pair set.

For every threshold a fresh `SemanticCache` (in-memory) stores the `stored` question
of every row, with the row id as its "answer". It then looks up three kinds of query:

  paraphrase  should hit its own row's answer                  (the benefit)
  near_miss   same topic, different intent: must NOT hit       (a false hit = wrong answer)
  unrelated   different domain: must NOT hit                   (a false hit = wrong answer)

A paraphrase that returns ANOTHER row's answer is also a wrong answer and is counted
as `paraphrase_wrong`. False hits are the number that matters: a miss costs one LLM
call, a false hit serves a wrong answer.

    python benchmarks/threshold_sweep.py
    python benchmarks/threshold_sweep.py --embedder hashing-words --json out.json
    python benchmarks/threshold_sweep.py --embedder minilm   # needs semantic-cache[local]
    python benchmarks/threshold_sweep.py --pairs my.jsonl --embedder openai   # needs a key

The data is synthetic (see data/README.md) and the default embedder is lexical, so
the numbers describe THIS embedder on THIS set, not embedding models in general.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from semantic_cache import Embedder, HashingEmbedder, SemanticCache

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PAIRS = ROOT / "data" / "support_pairs.jsonl"
DEFAULT_THRESHOLDS = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.99)
KINDS = ("paraphrase", "near_miss", "unrelated")
EMBEDDERS = ["hashing", "hashing-words", "minilm", "openai"]


def load_pairs(path: Path | str) -> list[dict]:
    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = [k for k in ("id", "stored", *KINDS) if k not in row]
        if missing:
            raise ValueError(f"{path}:{n} missing fields {missing}")
        rows.append(row)
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate ids in pairs file")
    if not rows:
        raise ValueError("no rows in pairs file")
    return rows


@dataclass(frozen=True)
class SweepPoint:
    threshold: float
    n: int                         # rows (each contributes one query of each kind)
    paraphrase_hits: int           # correct: returned the row's own answer
    paraphrase_wrong: int          # hit, but another row's answer
    near_miss_hits: int            # false hits
    unrelated_hits: int            # false hits

    @property
    def hit_rate(self) -> float:
        return self.paraphrase_hits / self.n

    @property
    def near_miss_rate(self) -> float:
        """Share of near-miss questions that were wrongly answered from the cache."""
        return self.near_miss_hits / self.n

    @property
    def unrelated_rate(self) -> float:
        """Share of unrelated questions that were wrongly answered from the cache."""
        return self.unrelated_hits / self.n

    @property
    def false_hit_rate(self) -> float:
        """Wrong answers over ALL 2n queries that should never hit. Mixing in the (easy)
        unrelated queries halves the near-miss rate, so read `near_miss_rate` first."""
        return (self.near_miss_hits + self.unrelated_hits) / (2 * self.n)

    @property
    def wrong_answer_share(self) -> float:
        """Share of all hits that served a wrong answer (0 when there are no hits)."""
        wrong = self.paraphrase_wrong + self.near_miss_hits + self.unrelated_hits
        hits = self.paraphrase_hits + wrong
        return wrong / hits if hits else 0.0


def make_embedder(name: str) -> Embedder:
    if name == "hashing":
        return HashingEmbedder()
    if name == "hashing-words":
        return HashingEmbedder(char_ngrams=False, bigrams=False)
    if name == "minilm":
        from semantic_cache import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    if name == "openai":
        from semantic_cache import OpenAIEmbedder

        return OpenAIEmbedder()
    raise ValueError(f"unknown embedder {name!r}")


class MemoEmbedder:
    """Embeds each distinct text once: a sweep re-asks the same ~120 questions per threshold."""

    def __init__(self, inner: Embedder) -> None:
        self._inner = inner
        self.dimension = inner.dimension
        self._memo: dict[str, list[float]] = {}

    def embed(self, text: str) -> list[float]:
        if text not in self._memo:
            self._memo[text] = self._inner.embed(text)
        return self._memo[text]


def _cache_for(rows: list[dict], embedder: Embedder, threshold: float) -> SemanticCache:
    cache = SemanticCache(embedder=embedder, similarity_threshold=threshold)
    for r in rows:
        cache.store("bench", r["stored"], r["id"], "bench")
    return cache


def sweep(
    rows: list[dict], embedder: Embedder, thresholds=DEFAULT_THRESHOLDS,
) -> list[SweepPoint]:
    points = []
    embedder = MemoEmbedder(embedder)
    for t in thresholds:
        cache = _cache_for(rows, embedder, t)
        para_ok = para_wrong = near = unrel = 0
        for r in rows:
            got = cache.lookup("bench", r["paraphrase"])
            if got == r["id"]:
                para_ok += 1
            elif got is not None:
                para_wrong += 1
            near += cache.lookup("bench", r["near_miss"]) is not None
            unrel += cache.lookup("bench", r["unrelated"]) is not None
        points.append(SweepPoint(t, len(rows), para_ok, para_wrong, near, unrel))
    return points


def similarity_profile(rows: list[dict], embedder: Embedder) -> dict[str, dict[str, float]]:
    """Best-match similarity per query kind (threshold 0 so every query reports one)."""
    cache = _cache_for(rows, embedder, 0.0)
    out = {}
    for kind in KINDS:
        sims = []
        for r in rows:
            res = cache.lookup_detailed("bench", r[kind])
            sims.append(res.similarity if res.similarity is not None else 0.0)
        out[kind] = {
            "min": min(sims), "median": statistics.median(sims), "max": max(sims),
        }
    return out


def zero_false_hit_point(points: list[SweepPoint]) -> SweepPoint | None:
    """Lowest threshold that serves no wrong answer AND still answers at least one paraphrase.

    "Zero wrong answers" at zero hits is vacuous (a cache that never hits is trivially safe), so
    thresholds with no correct hit do not count.
    """
    safe = [p for p in points
            if p.near_miss_hits + p.unrelated_hits + p.paraphrase_wrong == 0
            and p.paraphrase_hits > 0]
    return min(safe, key=lambda p: p.threshold) if safe else None


def to_markdown(points: list[SweepPoint]) -> str:
    n = points[0].n
    lines = [
        f"| threshold | paraphrase hits (of {n}) | hit rate | near-miss false hits (of {n}) "
        f"| near-miss false-hit rate | unrelated false hits (of {n}) "
        "| wrong-answer share of hits |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in points:
        lines.append(
            f"| {p.threshold:.2f} | {p.paraphrase_hits} | {p.hit_rate:.0%} | {p.near_miss_hits} "
            f"| {p.near_miss_rate:.0%} | {p.unrelated_hits} | {p.wrong_answer_share:.0%} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    ap.add_argument("--embedder", default="hashing", choices=EMBEDDERS)
    ap.add_argument("--json", type=Path, help="also write results as JSON")
    args = ap.parse_args(argv)

    rows = load_pairs(args.pairs)
    emb = make_embedder(args.embedder)
    points = sweep(rows, emb)
    profile = similarity_profile(rows, emb)

    print(f"embedder={args.embedder} rows={len(rows)} pairs_file={args.pairs.name}")
    print()
    print(to_markdown(points))
    print()
    print("best-match similarity by query kind (min / median / max):")
    for kind, s in profile.items():
        print(f"  {kind:<11} {s['min']:.3f} / {s['median']:.3f} / {s['max']:.3f}")
    zp = zero_false_hit_point(points)
    if zp:
        print(f"\nlowest swept threshold with zero wrong answers and at least one correct hit: "
              f"{zp.threshold:.2f} (hit rate {zp.hit_rate:.0%})")
    else:
        print("\nno swept threshold answers any paraphrase without also serving a wrong answer")
    if args.json:
        args.json.write_text(json.dumps({
            "embedder": args.embedder,
            "points": [asdict(p) | {"hit_rate": p.hit_rate, "false_hit_rate": p.false_hit_rate}
                       for p in points],
            "similarity_profile": profile,
        }, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
