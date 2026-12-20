# Monitored model in production

A small but complete MLOps loop: a propensity model is trained and registered in MLflow, served by FastAPI, every prediction is logged to MongoDB, Evidently checks the logged traffic for drift, and a GitHub Actions workflow retrains and promotes a new model when the checks fail.

> Status: work in progress. This README grows with each milestone.

## The problem

Most models I have seen fail quietly after go-live rather than loudly on day one. The world moves (interest rates, the economy, who the bank is calling) and a model trained on last year's customers keeps scoring this year's with the same confidence. This project is about the boring, important part: knowing when that happens and having a safe, automated way to respond.

## Planned architecture

1. Download a real public dataset and split it in time: an early period to train on and a later period that is replayed as "production traffic".
2. Train a model, log it to MLflow and register it with a `champion` alias.
3. Serve the champion with FastAPI and log every request and score to MongoDB.
4. Check the logged traffic for drift with Evidently and decide whether to retrain.
5. Retrain in GitHub Actions, compare challenger with champion and promote only if it is better.

## Tech stack

Python 3.12 (uv), MLflow, FastAPI, Evidently, MongoDB, scikit-learn, GitHub Actions, ruff, mypy, pytest.

## Run it locally (so far)

```bash
make setup   # uv sync + create .env from .env.example
make info    # show the effective configuration
make test    # run the tests
make lint    # ruff + mypy
```
