# semantic-cache

[![tests](https://github.com/darrshangovender/semantic-cache/actions/workflows/tests.yml/badge.svg)](https://github.com/darrshangovender/semantic-cache/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://python.org)
[![pgvector](https://img.shields.io/badge/pgvector-optional-4169E1?logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)

> A cache for LLM responses with two tiers: an exact-text hash, then embedding similarity above a threshold, isolated per namespace, with TTL. In-memory numpy by default (no database); Postgres + pgvector as an optional backend. Ships with a benchmark that reports the number that matters: how often it serves a wrong answer.

**Why this exists.** Users phrase the same question differently every time, so an exact-string cache catches few repeats. Embedding the prompt and matching by similarity catches more, but a similarity threshold can also answer a *different* question with a cached answer, and that costs more than the LLM call it saved. This makes both numbers measurable: the hit rate on paraphrases and the false-hit rate on near-misses, on your embedder and your data.

---

## Quick start

No API key, no database, no network:

```bash
pip install -e ".[dev]"
python examples/quickstart.py
```

```text
case               result    similarity  question
first ask          miss      -           How do I cancel my subscription?  (LLM called)
same words again   exact     1.00        How do I cancel my subscription?
extra spaces       exact     1.00        How  do I   cancel my subscription?
word overlap       semantic  0.83        cancel my subscription please
a real paraphrase  miss      -           I want to stop paying for my plan  (LLM called)
a near-miss        miss      -           How do I pause my subscription?  (LLM called)
unrelated          miss      -           What is the capital of Australia?  (LLM called)

4 LLM calls for 7 questions; 5 embedding calls (one per question that was not an exact repeat); exact hits 2, semantic hits 1
```

The default embedder is the offline, **lexical** `HashingEmbedder`: it matches shared words, not meaning, so "I want to stop paying for my plan" is a miss for "How do I cancel my subscription?" (see Results). For semantic matching pass a real embedder:

```python
from semantic_cache import SemanticCache, OpenAIEmbedder          # pip install -e ".[openai]"
# from semantic_cache import SentenceTransformerEmbedder            # pip install -e ".[local]"

cache = SemanticCache(embedder=OpenAIEmbedder(), similarity_threshold=0.9, ttl_hours=168)

@cache.cached(model="claude-sonnet-4-5", namespace="support-bot")   # key = the first argument only
def ask_support(question: str) -> str:
    return call_your_llm(question)
```

Other forms: `cache.get_or_compute(namespace, prompt, compute_fn, model=...)`, or `lookup_detailed` then `store(..., from_lookup=...)` as in the quick start. Postgres + pgvector (optional):

```python
from semantic_cache import PgVectorBackend, SemanticCache           # pip install -e ".[pgvector]"
emb = OpenAIEmbedder()
backend = PgVectorBackend("postgresql://user:pass@localhost/db", dimension=emb.dimension)
backend.ensure_schema()                                              # creates the table; checks the dimension
cache = SemanticCache(backend, embedder=emb)
```

`docker compose up -d` starts a local Postgres with pgvector for it (see Limitations: this backend has not been run against a live server by the author).

## How it works

```mermaid
flowchart LR
    P[prompt] --> N[normalise whitespace, sha256]
    N -->|exact hit| H[record hit, return]
    N -->|miss| E[embed ONCE]
    E --> K[nearest neighbour in the namespace, within TTL]
    K -->|similarity >= threshold| H
    K -->|below| L[call the LLM]
    L --> S["store(from_lookup): reuse the embedding"]
    S --> R[return answer]
    H --> R
```

1. The prompt's whitespace is collapsed and hashed. An exact match in the namespace, within the TTL, returns immediately; **no embedding is computed**.
2. Otherwise the prompt is embedded once and compared (cosine) with the namespace's stored prompts. A match needs `similarity >= similarity_threshold`.
3. On a miss the LLM runs and the answer is stored with the embedding the lookup already computed (the first version embedded the same prompt twice per miss).
4. TTL is enforced on read; `purge_expired()` deletes old rows. A bounded cache (`max_entries`) evicts expired entries first, then the least recently used.

## Results

The labelled set is `data/support_pairs.jsonl`: **30 synthetic** support-desk questions (see `data/README.md`), each with a paraphrase (should hit), a near-miss (same topic, different intent, must not hit) and an unrelated question (must not hit). For each threshold a fresh cache stores the 30 originals and looks up the other 90. A *false hit* is a wrong answer served from the cache. Command: `python benchmarks/threshold_sweep.py`.

**Offline `HashingEmbedder` (CI-tested; a test fails if this table drifts):**

| threshold | paraphrase hits (of 30) | hit rate | near-miss false hits (of 30) | near-miss false-hit rate | unrelated false hits (of 30) | wrong-answer share of hits |
|---|---|---|---|---|---|---|
| 0.30 | 4 | 13% | 25 | 83% | 0 | 89% |
| 0.40 | 2 | 7% | 11 | 37% | 0 | 87% |
| 0.50 | 1 | 3% | 6 | 20% | 0 | 88% |
| 0.60 | 0 | 0% | 3 | 10% | 0 | 100% |
| 0.70 | 0 | 0% | 1 | 3% | 0 | 100% |
| 0.80 | 0 | 0% | 0 | 0% | 0 | 0% |
| 0.85 | 0 | 0% | 0 | 0% | 0 | 0% |
| 0.90 | 0 | 0% | 0 | 0% | 0 | 0% |
| 0.95 | 0 | 0% | 0 | 0% | 0 | 0% |
| 0.99 | 0 | 0% | 0 | 0% | 0 | 0% |

```text
best-match similarity by query kind (min / median / max):
  paraphrase  0.081 / 0.241 / 0.580
  near_miss   0.123 / 0.354 / 0.780
  unrelated   0.057 / 0.101 / 0.265
```

**Local sentence-transformers model `all-MiniLM-L6-v2`** (a one-off run on 2026-10-14 with `python benchmarks/threshold_sweep.py --embedder minilm`, needs `pip install -e ".[local]"`; not part of CI):

| threshold | paraphrase hits (of 30) | hit rate | near-miss false hits (of 30) | near-miss false-hit rate | unrelated false hits (of 30) | wrong-answer share of hits |
|---|---|---|---|---|---|---|
| 0.30 | 23 | 77% | 28 | 93% | 0 | 60% |
| 0.40 | 21 | 70% | 26 | 87% | 0 | 60% |
| 0.50 | 15 | 50% | 21 | 70% | 0 | 62% |
| 0.60 | 9 | 30% | 14 | 47% | 0 | 64% |
| 0.70 | 4 | 13% | 7 | 23% | 0 | 64% |
| 0.80 | 1 | 3% | 1 | 3% | 0 | 50% |
| 0.85 | 0 | 0% | 1 | 3% | 0 | 100% |
| 0.90 | 0 | 0% | 0 | 0% | 0 | 0% |
| 0.95 | 0 | 0% | 0 | 0% | 0 | 0% |
| 0.99 | 0 | 0% | 0 | 0% | 0 | 0% |

```text
best-match similarity by query kind (min / median / max):
  paraphrase  0.274 / 0.552 / 0.805
  near_miss   0.240 / 0.581 / 0.882
  unrelated   0.076 / 0.150 / 0.292
```

What this does and does not show:

- On this set, **near-misses score as similar to the stored question as paraphrases do, with both embedders** (the median best-match similarity of near-misses is at or above the paraphrases' median). Raising the threshold removes the wrong answers only after it has removed almost every right one: there is no swept threshold that answers a paraphrase without also answering a near-miss wrongly. So on questions like "enable" vs "disable two-factor authentication", a threshold alone is not a safe gate.
- It is 30 rows, written by one person, with deliberately hard near-misses. Treat the rates as a demonstration of the method, not as a forecast for your traffic. Real traffic has fewer near-misses and your embedding model may separate them better: **run the harness on labelled pairs from your own data** (`--pairs your.jsonl`, same format) before choosing a threshold.
- The exact-hash tier has no false hits by construction and is where the dependable savings are. No saving percentage is claimed anywhere in this repo.
- The unrelated queries are never the problem (0 false hits at thresholds of 0.5 and above, for every embedder tried).

**Lookup latency** of the in-memory backend (`python benchmarks/latency.py`; one Windows 10 laptop that was running other work, so treat as an order of magnitude; microseconds, median / p95 over 200 calls):

| entries | exact hit | embed (hashing) | nearest scan |
|---|---|---|---|
| 100 | 68 / 348 | 738 / 5,424 | 53 / 124 |
| 1,000 | 66 / 100 | 954 / 4,551 | 509 / 3,595 |
| 10,000 | 25 / 64 | 1,013 / 6,868 | 4,822 / 81,687 |

An exact hit is a dictionary lookup. A similarity lookup pays one embedding (here the cheap hashing embedder; a real model or API call dominates) plus a cosine scan over the namespace's matrix.

## Choosing a threshold

Measure it. The shape of the trade-off is in the tables above: each step up in threshold buys fewer wrong answers and costs paraphrase hits. Practical rules that follow from the structure rather than from the numbers: put different apps and different models in different **namespaces**; keep the threshold high for anything where a wrong cached answer is costly (medical, legal, financial); and consider treating the semantic tier as "suggest, then verify" (for example with a cheap reranker or by asking the model to confirm) if the false-hit rate on your own pairs is not near zero.

## Design decisions

| Decision | Why |
|---|---|
| **Hash tier before embedding tier** | Verbatim repeats are common and free to catch. An embedding call to discover what a hash already knew is waste, and an exact hit never calls the embedder. |
| **Embed once per miss** (`Lookup.embedding`, `store(from_lookup=)`) | The first version embedded the same prompt in `lookup()` and again in `store()`. `from_lookup` also refuses a lookup that belongs to another prompt, because a vector attached to the wrong text would make the answer match the wrong questions. |
| **In-memory numpy by default, pgvector optional** | The cache should work, and be testable, with no infrastructure. The backend is a small protocol (`get_exact`, `nearest`, `upsert`, `record_hit`, `invalidate`, `purge_expired`, `count`). |
| **TTL enforced on read, plus `purge_expired()`** | No background thread to deploy. Expired rows are invisible immediately and deleted when you ask, or first when a bounded cache needs room. |
| **Namespaces** | Two apps sharing a keyspace eventually return one's answer to the other's user. |
| **Embedding dimension comes from the embedder** | The schema is generated for that dimension, and a mismatch fails at construction or `ensure_schema()`, not at INSERT. |
| **Zero vectors match by hash only** | Text with no features (only stopwords, or punctuation) has no direction; cosine to it is NaN in pgvector. |
| **`on_error="raise"` by default, `"miss"` optional** | A broken embedder or database should not be silent by default; with `"miss"`, `get_or_compute` calls the LLM anyway and warns. The caller's own mistakes (blank prompt) still raise. |

## Limitations

- **The pgvector backend has not been run against a live Postgres by its author.** It is tested with a recording fake connection (statements, parameters, error paths) and has an integration test (`tests/test_pgvector_integration.py`, set `SEMANTIC_CACHE_TEST_DSN`) that is skipped without a database and is not run in CI. Treat the first real run as the real test.
- **Filtered nearest-neighbour search can return a false miss on pgvector.** The HNSW index covers the vector only; `namespace` and `created_at` are applied after it, so rows from other namespaces or expired rows can crowd a valid near-hit out of the candidate list. pgvector 0.8's iterative scans or per-namespace partial indexes mitigate this; neither is configured here. Expired rows are not deleted until `purge_expired()`.
- **`PgVectorBackend` does not create its table by itself**: call `ensure_schema()` (or run `semantic_cache/schema.sql`, which is for 1536 dimensions). Above 2,000 dimensions pgvector cannot index `vector`, so no index is created and lookups scan exactly. A new connection is opened per operation unless you pass `connect=` (for example a `psycopg_pool` pool's `connection`).
- **The key is the normalised prompt text only.** The model, temperature and system prompt are not part of it (the decorator passes other arguments through but does not key on them), so give each model its own namespace. Case and punctuation are significant for the exact tier.
- **The default embedder is lexical.** It will not match paraphrases that share few words, and it scores opposites ("enable" / "disable") as close. `SentenceTransformerEmbedder` and `OpenAIEmbedder` are provided but are not exercised by the CI tests (the MiniLM table above was a one-off run).
- **In-memory backend limits.** Process-local, no persistence; one lock per backend; each similarity lookup scans the namespace's allocated matrix (O(capacity)); eviction scans all entries (O(n)); `max_entries` is global, so a busy namespace can evict others'.
- **No single-flight.** Two simultaneous identical misses both call the LLM.
- **`store(embedding=...)` takes a raw vector and does not check it belongs to the prompt**; prefer `from_lookup=`.
- **No content-based invalidation and no streaming support**: the cached unit is a complete string; if source data changes, invalidate the namespace.
- **`stats()` are per process** and reset on restart.

## Project layout

```
semantic-cache/
├── semantic_cache/
│   ├── cache.py          # SemanticCache, Lookup
│   ├── embeddings.py     # HashingEmbedder, SentenceTransformerEmbedder, OpenAIEmbedder
│   ├── backends/         # memory.py (default) · pgvector.py (optional) · base.py (protocol)
│   └── schema.sql        # DDL for 1536 dimensions (generated; a test keeps it in sync)
├── benchmarks/           # threshold_sweep.py (hit vs false-hit) · latency.py
├── data/                 # support_pairs.jsonl: 30 SYNTHETIC labelled question triples
├── examples/quickstart.py
├── docker-compose.yml    # optional local Postgres + pgvector
└── tests/                # 177 tests
```

## Tests

```bash
pytest tests/        # 176 passed, 1 skipped (the pgvector integration test), offline
ruff check .         # 0 findings
```

Covered: both tiers; TTL at the boundary; namespace isolation; embed-once on every path; eviction (expired first, LRU, never the entry being written); thread safety; zero, huge and subnormal vectors; NaN and wrong-shape embedders; the memory backend against its own invariants; the pgvector SQL, parameters and failure paths through a fake connection; the benchmark's own logic against embedders with known answers; and that the README's quick-start output and sweep table are what the scripts print.

Built by [Darrshan Govender](https://github.com/darrshangovender) · [Agulhas Code](https://agulhascode.co.za)
