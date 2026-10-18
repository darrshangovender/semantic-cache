# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Breaking
- `SemanticCache(dsn, ...)` is now `SemanticCache(backend=None, ...)`. With no backend it uses the
  in-memory numpy store and needs no database. A Postgres DSN string is still accepted as the first
  argument and selects the pgvector backend, which now needs `pip install "semantic-cache[pgvector]"`.
- The default embedder is the offline `HashingEmbedder` (lexical) instead of OpenAI.
  `openai` and `psycopg` are no longer hard dependencies; `numpy` is.

### Added
- `MemoryBackend` (numpy, thread-safe, optional `max_entries` LRU eviction) and `PgVectorBackend`
  behind one `Backend` protocol.
- `HashingEmbedder` (deterministic, no network), `SentenceTransformerEmbedder` (extra `local`),
  dimension taken from the embedder everywhere; the pgvector schema is generated for that dimension.
- `lookup_detailed()` (tier, similarity, matched prompt, embedding), `get_or_compute()`,
  `purge_expired()`, `size()`, `stats()`, an injectable clock, `docker-compose.yml` for an optional
  local pgvector.
- `benchmarks/threshold_sweep.py`: hit rate and false-hit rate across thresholds on a bundled,
  labelled, synthetic paraphrase / near-miss / unrelated set (`data/support_pairs.jsonl`).
  `benchmarks/latency.py`: lookup latency by cache size.
- `store(from_lookup=...)`: reuse a lookup's embedding, refusing a lookup that belongs to another prompt.
  `on_error="miss"` to call the LLM when the embedder or store fails. `examples/quickstart.py`.
- 177 tests (was 3), including a regression for each fix below.

### Fixed (found by independent review of this version)
- **`.gitignore` ignored the benchmark data** (`data/*` with only YAML exceptions), so a fresh clone failed
  at test collection. All seven repos' ignore files now keep `data/*.jsonl`, `.json`, `.txt` and `.md`.
- LRU eviction ignored the TTL (an expired entry could outlive a fresh one) and a re-stored entry kept its
  old `last_hit_at`; expired entries are now evicted first and a store counts as use.
- `ensure_schema` rejected an untyped `vector` column; the HNSW DDL failed above 2,000 dimensions (it is now
  skipped with a comment); index names were fixed, so a second table got no indexes (derived from the table).
- A raw `embedding=` could be attached to the wrong prompt, making the answer match the wrong questions.
- The decorator rejected `fn(question="...")`, silently cached the coroutine of an `async def`, and an embedder
  outage stopped the LLM call; keyword prompts work, async functions are refused, and `on_error="miss"` is available.
- Non-ASCII text (Arabic, Chinese, accented Latin) was dropped by the embedder's tokeniser and matched by hash only.
- An absurd `ttl_hours` overflowed at lookup time; embeddings with huge magnitudes overflowed to a zero vector.
- Benchmark: the headline "false-hit rate" averaged in the easy unrelated queries and halved the near-miss rate,
  and a threshold with zero hits counted as a safe operating point; near-miss rates are reported separately and
  a safe point needs at least one correct hit.

### Fixed
- **Double embedding on every miss.** `lookup()` embedded the prompt and `store()` embedded the same
  prompt again. A miss through `get_or_compute()` or `@cached` now embeds once; manual callers can pass
  `store(..., embedding=lookup.embedding)`. Exact hits never embed.
- Expired rows were never deleted: `purge_expired()` removes them.
- An embedder of the wrong dimension, or returning NaN, failed at INSERT time with a raw Postgres
  error; it is now rejected at the call, and the backend/embedder dimension is checked at construction.
- Blank prompts or namespaces, a non-string response, and a zero embedding (prompt made only of
  stopwords) are handled explicitly; a zero vector can be found by hash but never by similarity
  (cosine distance to a zero vector is NaN in pgvector).
- `NOW()` in the upsert replaced by the caller's clock, so TTL behaviour is testable.
- Threshold edge: identical vectors can score 0.9999999999999999, which missed a threshold of 1.0.
- `ivfflat` index (trained on an empty table, poor recall) replaced by `hnsw` in the schema.
- Removed the unsourced "30-80% LLM cost savings" claim and the unsourced hit-rate comment from the
  source docstring. Every figure in the README now comes from a script in `benchmarks/`.

## [0.1.0] - 2026-10-09

### Added
- Two-tier cache for LLM responses on Postgres + pgvector: SHA-256 exact tier, cosine nearest-neighbour
  tier, TTL on read, per-namespace isolation, decorator API.
