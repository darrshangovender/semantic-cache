"""Embedders.

`HashingEmbedder` is the offline default: deterministic, dependency-free beyond
numpy, no model files and no network. It is a LEXICAL embedder (hashed word and
character n-grams), so it measures word overlap, not meaning. Swap in a real
model through the `Embedder` protocol for semantic matching; `OpenAIEmbedder`
is provided as an optional extra.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol, runtime_checkable

import numpy as np

_WORD = re.compile(r"[^\W_]+")        # letters and digits in any script (not just ASCII)

#: Small English stopword list. Dropping these stops "how do I ..." from
#: dominating every support question's similarity.
STOPWORDS = frozenset(
    "a an and are as at be but by can could did do does for from had has have how i if in into "
    "is it its me my of on or our should so than that the their then there these they this to "
    "us was we were what when where which who why will with would you your".split()
)


@runtime_checkable
class Embedder(Protocol):
    """Anything that turns a string into a vector of fixed dimension."""

    dimension: int

    def embed(self, text: str) -> list[float]: ...


def _bucket(token: str, dimension: int) -> tuple[int, float]:
    """Stable (index, sign) for a feature. `hash()` is salted per process, so use blake2b."""
    h = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    n = int.from_bytes(h, "big")
    return n % dimension, 1.0 if (n >> 63) & 1 else -1.0


class HashingEmbedder:
    """Deterministic lexical embedder using the hashing trick.

    Features: lower-cased words (minus stopwords), word bigrams and, optionally,
    character trigrams inside each word (so "subscribe" and "subscription" share
    mass). Counts are sub-linearly scaled and the vector is L2-normalised.
    Text with no features (empty, or only stopwords) embeds to the zero vector.
    """

    def __init__(
        self,
        dimension: int = 512,
        *,
        char_ngrams: bool = True,
        bigrams: bool = True,
        stopwords: frozenset[str] = STOPWORDS,
    ) -> None:
        if dimension < 8:
            raise ValueError("dimension must be >= 8")
        self.dimension = dimension
        self.char_ngrams = char_ngrams
        self.bigrams = bigrams
        self.stopwords = stopwords

    def _features(self, text: str) -> dict[str, float]:
        words = [w for w in _WORD.findall(text.casefold()) if w not in self.stopwords]
        feats: dict[str, float] = {}

        def add(key: str, weight: float) -> None:
            feats[key] = feats.get(key, 0.0) + weight

        for w in words:
            add("w:" + w, 1.0)
            if self.char_ngrams and len(w) > 3:
                padded = f"^{w}$"
                for i in range(len(padded) - 2):
                    add("c:" + padded[i : i + 3], 0.35)
        if self.bigrams:
            for a, b in zip(words, words[1:], strict=False):
                add(f"b:{a}_{b}", 0.6)
        return feats

    def embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dimension)
        for key, weight in self._features(text).items():
            idx, sign = _bucket(key, self.dimension)
            vec[idx] += sign * weight
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()


class SentenceTransformerEmbedder:
    """Local sentence-transformers model (optional extra: `semantic-cache[local]`).

    Runs on your machine after the model has been downloaded once; no API key.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover - exercised only without the extra
            raise ImportError(
                "SentenceTransformerEmbedder needs sentence-transformers: "
                "pip install 'semantic-cache[local]'"
            ) from e
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        self.dimension = int(self._model.get_sentence_embedding_dimension())

    def embed(self, text: str) -> list[float]:
        return [float(x) for x in self._model.encode(text, normalize_embeddings=True)]


class OpenAIEmbedder:
    """OpenAI embeddings (optional extra: `pip install semantic-cache[openai]`)."""

    _DIMENSIONS = {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072,
                   "text-embedding-ada-002": 1536}

    def __init__(
        self, model: str = "text-embedding-3-small", api_key: str | None = None,
        dimension: int | None = None,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as e:  # pragma: no cover - exercised only without the extra
            raise ImportError(
                "OpenAIEmbedder needs the openai package: pip install 'semantic-cache[openai]'"
            ) from e
        if dimension is None and model not in self._DIMENSIONS:
            raise ValueError(f"unknown model {model!r}: pass dimension=")
        self.model = model
        self.dimension = dimension or self._DIMENSIONS[model]
        # Only the text-embedding-3 models accept a reduced `dimensions`.
        native = self._DIMENSIONS.get(model)
        self._request_dimensions = dimension if dimension not in (None, native) else None
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))

    def embed(self, text: str) -> list[float]:
        kwargs = {"dimensions": self._request_dimensions} if self._request_dimensions else {}
        resp = self.client.embeddings.create(model=self.model, input=text, **kwargs)
        return list(resp.data[0].embedding)
