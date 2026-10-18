"""semantic-cache: cache LLM responses by exact text, then by embedding similarity."""

from .backends import Backend, CacheEntry, MemoryBackend, PgVectorBackend, schema_sql
from .cache import Lookup, SemanticCache, normalise_prompt
from .embeddings import Embedder, HashingEmbedder, OpenAIEmbedder, SentenceTransformerEmbedder

__version__ = "0.1.0"
__all__ = [
    "Backend",
    "CacheEntry",
    "Embedder",
    "HashingEmbedder",
    "Lookup",
    "MemoryBackend",
    "OpenAIEmbedder",
    "PgVectorBackend",
    "SentenceTransformerEmbedder",
    "SemanticCache",
    "normalise_prompt",
    "schema_sql",
]
