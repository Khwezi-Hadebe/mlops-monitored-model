# Monitored model in production: common commands. Run `make help` for the list.

PY_SRC := src tests
RUN := uv run
# MLflow prints an assistant hint on every import; it is noise for this project.
export MLFLOW_DISABLE_AGENT_HINT := 1

.PHONY: help setup info download data profile train backtest mlflow-ui test lint format clean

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

train:  ## Train on the reference period, log to MLflow and register the champion
	$(RUN) python -m bank_mlops train

backtest:  ## Score the frozen champion month by month (reports/backtest.md)
	$(RUN) python -m bank_mlops backtest

mlflow-ui:  ## Open the MLflow UI on http://localhost:5000
	$(RUN) mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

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
