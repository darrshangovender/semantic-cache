"""The benchmark harness: its own logic is tested with embedders whose answers are known."""

from __future__ import annotations

import json

import pytest

from benchmarks import threshold_sweep as ts

ROWS = ts.load_pairs(ts.DEFAULT_PAIRS)


class OracleEmbedder:
    """Perfect: paraphrases share the stored question's vector, everything else is orthogonal."""

    dimension = 64

    def __init__(self, rows):
        self.vec = {}
        for i, r in enumerate(rows):
            self.vec[r["stored"]] = i
            self.vec[r["paraphrase"]] = i
            self.vec[r["near_miss"]] = len(rows) + i
            self.vec[r["unrelated"]] = 2 * len(rows) + i

    def embed(self, text):
        v = [0.0] * self.dimension
        v[self.vec[text] % self.dimension] = 1.0
        return v


class CreduloutEmbedder:
    """Worst case: near-misses are indistinguishable from the stored question."""

    dimension = 64

    def __init__(self, rows):
        self.vec = {}
        for i, r in enumerate(rows):
            for k in ("stored", "paraphrase", "near_miss"):
                self.vec[r[k]] = i
            self.vec[r["unrelated"]] = 40 + i % 20

    def embed(self, text):
        v = [0.0] * self.dimension
        v[self.vec[text] % 40 if self.vec[text] < 40 else self.vec[text]] = 1.0
        return v


def test_bundled_data_is_well_formed():
    assert len(ROWS) == 30
    texts = [r[k] for r in ROWS for k in ("stored", *ts.KINDS)]
    assert len(set(texts)) == len(texts), "every question must be distinct"


def test_a_perfect_embedder_scores_full_hit_rate_and_zero_false_hits():
    # 30 rows x 4 kinds needs 120 distinct axes
    class Wide(OracleEmbedder):
        dimension = 128

    p = ts.sweep(ROWS, Wide(ROWS), thresholds=(0.5,))[0]
    counts = (p.paraphrase_hits, p.paraphrase_wrong, p.near_miss_hits, p.unrelated_hits)
    assert counts == (30, 0, 0, 0)
    assert p.hit_rate == 1.0 and p.false_hit_rate == 0.0 and p.wrong_answer_share == 0.0


def test_an_embedder_that_cannot_separate_near_misses_scores_false_hits():
    class Wide(CreduloutEmbedder):
        dimension = 128

        def embed(self, text):
            v = [0.0] * self.dimension
            v[self.vec[text]] = 1.0
            return v

    p = ts.sweep(ROWS, Wide(ROWS), thresholds=(0.9,))[0]
    assert p.near_miss_hits == 30 and p.paraphrase_hits == 30
    assert p.false_hit_rate == pytest.approx(0.5)
    assert p.wrong_answer_share == pytest.approx(0.5)


def test_hits_and_false_hits_never_increase_as_the_threshold_rises():
    pts = ts.sweep(ROWS, ts.make_embedder("hashing"))
    for a, b in zip(pts, pts[1:], strict=False):
        assert b.paraphrase_hits <= a.paraphrase_hits
        assert b.near_miss_hits <= a.near_miss_hits
        assert b.unrelated_hits <= a.unrelated_hits


def test_sweep_is_deterministic():
    emb = ts.make_embedder("hashing")
    assert ts.sweep(ROWS, emb) == ts.sweep(ROWS, ts.make_embedder("hashing"))


def test_at_threshold_one_nothing_hits_for_distinct_questions():
    p = ts.sweep(ROWS, ts.make_embedder("hashing"), thresholds=(1.0,))[0]
    assert p.paraphrase_hits == p.near_miss_hits == p.unrelated_hits == 0


def test_documented_finding_lexical_embedder_scores_near_misses_above_paraphrases():
    """The README states this; if the data or embedder change, the README must change."""
    prof = ts.similarity_profile(ROWS, ts.make_embedder("hashing"))
    assert prof["near_miss"]["median"] > prof["paraphrase"]["median"]
    assert prof["unrelated"]["median"] < prof["paraphrase"]["median"]


def test_zero_false_hit_point_picks_the_lowest_safe_threshold():
    pts = [
        ts.SweepPoint(0.5, 10, 8, 0, 3, 0),
        ts.SweepPoint(0.7, 10, 6, 0, 0, 0),
        ts.SweepPoint(0.9, 10, 2, 0, 0, 0),
    ]
    assert ts.zero_false_hit_point(pts).threshold == 0.7
    assert ts.zero_false_hit_point(pts[:1]) is None
    wrong = [ts.SweepPoint(0.5, 10, 8, 1, 0, 0)]       # a paraphrase answered with the wrong row
    assert ts.zero_false_hit_point(wrong) is None


def test_metric_definitions():
    p = ts.SweepPoint(0.8, n=10, paraphrase_hits=6, paraphrase_wrong=1, near_miss_hits=2,
                      unrelated_hits=1)
    assert p.hit_rate == 0.6
    assert p.false_hit_rate == pytest.approx(3 / 20)
    assert p.wrong_answer_share == pytest.approx(4 / 10)     # 4 wrong of 10 hits
    assert ts.SweepPoint(0.99, 10, 0, 0, 0, 0).wrong_answer_share == 0.0


def test_load_pairs_validation(tmp_path):
    good = {"id": "a", "stored": "s", "paraphrase": "p", "near_miss": "n", "unrelated": "u"}
    f = tmp_path / "x.jsonl"
    f.write_text(json.dumps(good) + "\n\n", encoding="utf-8")
    assert len(ts.load_pairs(f)) == 1
    f.write_text(json.dumps({"id": "a", "stored": "s"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing fields"):
        ts.load_pairs(f)
    f.write_text(json.dumps(good) + "\n" + json.dumps(good) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        ts.load_pairs(f)
    f.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no rows"):
        ts.load_pairs(f)


def test_cli_prints_a_table_and_writes_json(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert ts.main(["--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "| threshold |" in text and "embedder=hashing rows=30" in text
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data["points"]) == len(ts.DEFAULT_THRESHOLDS)
    assert set(data["similarity_profile"]) == set(ts.KINDS)


def test_unknown_embedder_name_rejected():
    with pytest.raises(ValueError, match="unknown embedder"):
        ts.make_embedder("nope")
