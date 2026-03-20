PYTHON ?= python
CONFIG ?= configs/experiment/pilot_baseline.yaml

.PHONY: train compare aggregate lint

train:
	uv run $(PYTHON) -m recursive_unets.cli.train_compare --config $(CONFIG)

compare:
	uv run $(PYTHON) -m recursive_unets.cli.train_compare --compare baseline_vs_fractal

aggregate:
	uv run $(PYTHON) scripts/aggregate_results.py --runs-dir runs --output artifacts/results.csv

lint:
	uv run ruff check src scripts
