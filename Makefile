# Monitored model in production: common commands. Run `make help` for the list.

PY_SRC := src tests
RUN := uv run
# MLflow prints an assistant hint on every import; it is noise for this project.
export MLFLOW_DISABLE_AGENT_HINT := 1

.PHONY: help setup info download data profile train backtest mlflow-ui mongo serve simulate monitor retrain demo demo-live reset-local test lint format clean

help:  ## Show this help
	@grep -E '^[a-z0-9-]+:.*## ' $(firstword $(MAKEFILE_LIST)) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-14s %s\n", $$1, $$2}'

setup:  ## Install Python 3.12 dependencies and create .env from the example
	uv sync --python 3.12
	@test -f .env || cp .env.example .env

info:  ## Show the effective configuration
	$(RUN) python -m bank_mlops info

# --- Data and model -------------------------------------------------------------------------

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

# --- Serving and monitoring -----------------------------------------------------------------

mongo:  ## Start MongoDB in Docker (docker compose up -d mongo)
	docker compose up -d mongo

serve:  ## Start the scoring API on http://localhost:8000 (docs at /docs)
	$(RUN) uvicorn bank_mlops.api.app:create_default_app --factory --port 8000

simulate:  ## Replay production months against the API, e.g. make simulate PERIODS="2009-03 2009-04"
	$(RUN) python -m bank_mlops simulate $(if $(PERIODS),--periods $(PERIODS),)

monitor:  ## Check drift (Evidently) and live performance; decide whether to retrain
	$(RUN) python -m bank_mlops monitor

retrain:  ## Train a challenger on new labelled traffic; promote it if it beats the champion
	$(RUN) python -m bank_mlops retrain --reason "$(or $(REASON),manual)"

# --- The whole loop -------------------------------------------------------------------------

demo: reset-local train  ## Replay every production month: serve, monitor, retrain (in memory)
	$(RUN) python -m bank_mlops demo

demo-live: reset-local train  ## Same as demo but logs to the real MongoDB (fills the dashboard)
	$(RUN) python -m bank_mlops demo --live-mongo

reset-local:  ## Delete the local MLflow registry and drift report (not MongoDB, not data)
	rm -rf mlflow.db mlruns reports/drift

# --- Quality --------------------------------------------------------------------------------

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
