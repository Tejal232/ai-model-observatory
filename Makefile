.PHONY: install lint test up down logs synth meteval worker clean fetch-data

install:
	python -m venv .venv
	.venv/Scripts/pip install -e ".[dev]" || .venv/bin/pip install -e ".[dev]"

# Datasets need manual consent (Kaggle/UCI forms). Download per README table
# into ./data with these names; the injector and fetchers expect them there.
fetch-data:
	mkdir -p data 2>/dev/null || true
	@echo "Place CSVs in ./data: covertype.csv creditcard.csv airline.csv amazon_subset.csv epetitions.csv twitter_complaints.csv"

lint:
	ruff check src tests
	mypy src

test:
	pytest

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f --tail=100

# Replay a stream with injected ground-truth drift episodes
synth:
	python -m model_observatory.inject_synthetics.streams --stream covertype --run-id demo

# Produce the detector scorecard (TPR, FPR/week, TTD, precision@alert)
meteval:
	python -m model_observatory.meta_eval.report --run-id demo

worker:
	python -m model_observatory.worker --once

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist src/*.egg-info
