.PHONY: install test lint bench clean

install:
	pip install -e ".[dev]"

test:
	pytest tests/

lint:
	ruff check .

# Offline: threshold sweep (hit rate vs false-hit rate) and lookup latency.
bench:
	python benchmarks/threshold_sweep.py
	python benchmarks/threshold_sweep.py --embedder hashing-words
	python benchmarks/latency.py

clean:
	rm -rf .pytest_cache .ruff_cache *.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
