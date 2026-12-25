.DEFAULT_GOAL := help
.PHONY: help setup models serve check law benchmark experiments score figures screenshots \
	test lint format typecheck ci

help: ## Show this list
	@awk 'BEGIN {FS = ":.*## "} /^[a-z-]+:.*## / {printf "  %-12s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install the locked dependencies, without the model libraries
	uv sync --locked

models: ## Install PyTorch and Transformers too; the model itself comes with the first question
	uv sync --locked --extra models

serve: ## Start the web page on http://127.0.0.1:8000 (needs `make models`)
	uv run --extra models kadry serve

check: ## Look for contradictions in the knowledge base
	uv run kadry check

law: ## Compare the answers with the law as it is today (needs the network)
	uv run kadry law check

benchmark: ## Tune, rank and score all methods (needs `make models`, two to three minutes)
	uv run --extra models python scripts/benchmark.py tune
	uv run --extra models python scripts/benchmark.py predict
	uv run python scripts/benchmark.py score

experiments: ## Everything else the README measures (needs `make models`, about four minutes)
	uv run --extra models python scripts/experiments.py
	uv run python scripts/law_change.py

score: ## Recompute results/benchmark.json from the committed rankings
	uv run python scripts/benchmark.py score

figures: ## Draw the charts of the README
	uv run python scripts/figures.py

screenshots: ## Photograph the web page (needs `make models` and Chrome)
	uv run --extra models python scripts/screenshots.py

test: ## Run the tests
	uv run pytest

lint: ## Lint and check the formatting
	uv run ruff check .
	uv run ruff format --check .

format: ## Fix what the linter can fix and reformat
	uv run ruff check --fix .
	uv run ruff format .

typecheck: ## Check the types
	uv run mypy

ci: lint typecheck test ## Everything the CI runs except the questions on the command line
