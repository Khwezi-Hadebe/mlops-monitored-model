# Monitored model in production: common commands. Run `make help` for the list.

PY_SRC := src tests
RUN := uv run

.PHONY: help setup info download data profile test lint format clean

help:  ## Show this help
	@grep -E '^[a-z0-9-]+:.*## ' $(firstword $(MAKEFILE_LIST)) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-14s %s\n", $$1, $$2}'

setup:  ## Install Python 3.12 dependencies and create .env from the example
	uv sync --python 3.12
	@test -f .env || cp .env.example .env

info:  ## Show the effective configuration
	$(RUN) python -m bank_mlops info

download:  ## Download the UCI Bank Marketing dataset into data/raw
	$(RUN) python -m bank_mlops download

data: download  ## Download, clean, validate and split the data into data/processed
	$(RUN) python -m bank_mlops prepare

profile:  ## Write the per-month data profile to reports/data_profile.md
	$(RUN) python -m bank_mlops profile

test:  ## Run the tests (no services or downloads needed)
	$(RUN) python -m pytest

lint:  ## Lint, format-check and type-check the code
	$(RUN) ruff check $(PY_SRC)
	$(RUN) ruff format --check $(PY_SRC)
	$(RUN) mypy

format:  ## Auto-format the code
	$(RUN) ruff check --fix $(PY_SRC)
	$(RUN) ruff format $(PY_SRC)

clean:  ## Remove caches (keeps downloaded data, MLflow runs and reports)
	rm -rf .pytest_cache .mypy_cache .ruff_cache
