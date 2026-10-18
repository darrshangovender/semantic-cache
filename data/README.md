# Benchmark data (synthetic)

`support_pairs.jsonl` is **synthetic**. The questions were written for this repository to
resemble a generic SaaS support desk. They are not real customer queries, and nothing here
comes from any client or employer.

Each line has four strings:

| field | meaning | a cache hit on it is |
|---|---|---|
| `stored` | the question whose answer is in the cache | |
| `paraphrase` | the same question, reworded | correct, if it returns `stored`'s answer |
| `near_miss` | same topic, different intent: the answer to `stored` would be wrong | a **false hit** |
| `unrelated` | different domain entirely | a **false hit** |

Labels are the author's judgement. Some `near_miss` rows are arguable (for example whether
"How do I pause my subscription?" needs a different answer from "How do I cancel it?"), and
30 rows is a small set: the benchmark reports counts alongside rates for that reason.

To evaluate your own embedder or data, write a file in the same format and run
`python benchmarks/threshold_sweep.py --pairs your.jsonl`.
