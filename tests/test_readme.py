"""The README's quoted output is what the scripts print."""

from __future__ import annotations

import contextlib
import importlib.util
import io
from pathlib import Path

from benchmarks import threshold_sweep as ts

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_quickstart_output_in_the_readme_is_real():
    spec = importlib.util.spec_from_file_location("quickstart", ROOT / "examples" / "quickstart.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mod.main()
    assert buf.getvalue().rstrip() in README


def test_quickstart_embeds_once_per_non_repeated_question():
    spec = importlib.util.spec_from_file_location("quickstart2", ROOT / "examples" / "quickstart.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with contextlib.redirect_stdout(io.StringIO()):
        mod.main()
    stats = mod.cache.stats()
    assert stats["embed_calls"] == 5 and stats["exact_hits"] == 2


def test_hashing_sweep_table_and_profile_in_the_readme_are_real():
    rows = ts.load_pairs(ts.DEFAULT_PAIRS)
    emb = ts.make_embedder("hashing")
    assert ts.to_markdown(ts.sweep(rows, emb)) in README
    prof = ts.similarity_profile(rows, emb)
    for kind, s in prof.items():
        assert f"{kind:<11} {s['min']:.3f} / {s['median']:.3f} / {s['max']:.3f}" in README


def test_readme_claims_about_the_findings_hold_for_the_offline_embedder():
    rows = ts.load_pairs(ts.DEFAULT_PAIRS)
    prof = ts.similarity_profile(rows, ts.make_embedder("hashing"))
    assert prof["near_miss"]["median"] >= prof["paraphrase"]["median"]
    pts = ts.sweep(rows, ts.make_embedder("hashing"))
    assert all(p.unrelated_hits == 0 for p in pts if p.threshold >= 0.5)


def test_readme_has_no_savings_percentage_claim():
    lowered = README.lower()
    assert "30-80" not in lowered and "30–80" not in lowered and "saves 30" not in lowered


def test_minilm_numbers_are_labelled_as_a_one_off_not_ci():
    assert "one-off run" in README and "not part of CI" in README


def test_latency_table_is_labelled_machine_dependent():
    assert "benchmarks/latency.py" in README and "order of magnitude" in README
