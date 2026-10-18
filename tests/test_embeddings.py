"""HashingEmbedder: determinism, geometry and edge cases."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from semantic_cache import Embedder, HashingEmbedder


def cos(a, b) -> float:
    return float(np.dot(a, b))


def test_satisfies_the_embedder_protocol():
    assert isinstance(HashingEmbedder(), Embedder)


def test_output_has_the_declared_dimension_and_unit_norm():
    e = HashingEmbedder(dimension=128)
    v = np.asarray(e.embed("how do I cancel my subscription"))
    assert v.shape == (128,) == (e.dimension,)
    assert np.linalg.norm(v) == pytest.approx(1.0)


def test_same_text_same_vector_every_time():
    e = HashingEmbedder()
    assert e.embed("reset my password") == e.embed("reset my password")


def test_vectors_are_identical_across_processes_with_different_hash_seeds():
    """Python's built-in hash() is salted per process; the embedder must not use it."""
    code = ("from semantic_cache import HashingEmbedder;"
            "print(round(sum(HashingEmbedder().embed('cancel my subscription')[:50]), 9))")
    outs = {
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ, "PYTHONHASHSEED": seed}, check=True).stdout
        for seed in ("1", "2", "12345")
    }
    assert len(outs) == 1


def test_case_and_punctuation_do_not_change_the_vector():
    e = HashingEmbedder()
    assert e.embed("Cancel my SUBSCRIPTION!") == e.embed("cancel, my subscription")


def test_stopword_only_and_empty_text_embed_to_zero():
    e = HashingEmbedder()
    for text in ("", "   ", "how do I", "!!!", "what is it"):
        assert not any(e.embed(text)), text


def test_overlapping_questions_are_closer_than_unrelated_ones():
    e = HashingEmbedder()
    a = e.embed("how do I cancel my subscription")
    b = e.embed("cancel subscription")
    c = e.embed("what is the capital of australia")
    assert cos(a, b) > 0.8
    assert cos(a, c) < 0.2


def test_character_ngrams_give_credit_for_shared_word_stems():
    with_chars = HashingEmbedder(char_ngrams=True)
    without = HashingEmbedder(char_ngrams=False)
    a, b = "subscribing", "subscription"
    assert cos(with_chars.embed(a), with_chars.embed(b)) > 0.3
    assert cos(without.embed(a), without.embed(b)) == pytest.approx(0.0, abs=1e-9)


def test_word_order_matters_only_through_bigrams():
    full = HashingEmbedder()
    words = HashingEmbedder(bigrams=False, char_ngrams=False)
    same_bag = cos(words.embed("alpha beta gamma"), words.embed("gamma beta alpha"))
    assert same_bag == pytest.approx(1.0)
    assert cos(full.embed("alpha beta gamma"), full.embed("gamma beta alpha")) < 0.99


def test_a_lexical_embedder_cannot_tell_opposites_apart():
    """Documented limitation: 'enable' and 'disable' questions are close."""
    e = HashingEmbedder()
    sim = cos(e.embed("How do I enable two-factor authentication?"),
              e.embed("How do I disable two-factor authentication?"))
    assert sim > 0.6


@pytest.mark.parametrize("bad", [0, 1, 7, -5])
def test_tiny_dimension_rejected(bad):
    with pytest.raises(ValueError):
        HashingEmbedder(dimension=bad)


def test_different_dimensions_give_different_vectors():
    assert len(HashingEmbedder(64).embed("hello world")) == 64
    assert len(HashingEmbedder(1024).embed("hello world")) == 1024


def test_unicode_text_is_handled():
    e = HashingEmbedder()
    v = e.embed("ŝubscription 订阅 cancel")      # non-ascii tokens simply drop out of [a-z0-9]+
    assert np.linalg.norm(v) == pytest.approx(1.0)
