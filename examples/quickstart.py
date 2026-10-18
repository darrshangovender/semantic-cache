"""Offline quick start: a fake LLM behind the cache, a handful of lookups, what each one did.

    python examples/quickstart.py

No API key, no database, no network. The "LLM" is a function that counts its calls. The
default embedder is the lexical HashingEmbedder, so "similar" here means "shares words":
the last rows show where that helps and where it does not.

The loop uses the explicit two-step form (`lookup_detailed`, then `store(from_lookup=...)`),
which embeds each new question exactly once. `cache.get_or_compute(...)` and the `@cache.cached`
decorator do the same thing in one call.
"""

from __future__ import annotations

from semantic_cache import SemanticCache

llm_calls = 0


def call_llm(prompt: str) -> str:
    """Stand-in for a real model call."""
    global llm_calls
    llm_calls += 1
    return f"answer #{llm_calls} to: {prompt}"


cache = SemanticCache(similarity_threshold=0.6, ttl_hours=24)     # in-memory, offline embedder

QUESTIONS = [
    ("first ask", "How do I cancel my subscription?"),
    ("same words again", "How do I cancel my subscription?"),
    ("extra spaces", "How  do I   cancel my subscription?"),
    ("word overlap", "cancel my subscription please"),
    ("a real paraphrase", "I want to stop paying for my plan"),
    ("a near-miss", "How do I pause my subscription?"),
    ("unrelated", "What is the capital of Australia?"),
]


def main() -> None:
    print(f"{'case':<18} {'result':<9} {'similarity':<11} question")
    for label, question in QUESTIONS:
        found = cache.lookup_detailed("support-bot", question)
        if found.hit:
            answer_note = ""
        else:
            answer = call_llm(question)
            cache.store("support-bot", question, answer, "demo-model", from_lookup=found)
            answer_note = "  (LLM called)"
        sim = f"{found.similarity:.2f}" if found.similarity is not None else "-"
        print(f"{label:<18} {found.tier or 'miss':<9} {sim:<11} {question}{answer_note}")
    s = cache.stats()
    print(f"\n{llm_calls} LLM calls for {len(QUESTIONS)} questions; "
          f"{int(s['embed_calls'])} embedding calls "
          f"(one per question that was not an exact repeat); "
          f"exact hits {int(s['exact_hits'])}, semantic hits {int(s['semantic_hits'])}")


if __name__ == "__main__":
    main()
