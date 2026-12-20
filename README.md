# Monitored model in production

A small but complete MLOps loop: a propensity model is trained and registered in MLflow, served by FastAPI, every prediction is logged to MongoDB, Evidently checks the logged traffic for drift, and a GitHub Actions workflow retrains and promotes a new model when the checks fail.

> Status: work in progress. This README grows with each milestone.

## The problem

Most models I have seen fail quietly after go-live rather than loudly on day one. The world moves (interest rates, the economy, who the bank is calling) and a model trained on last year's customers keeps scoring this year's with the same confidence. This project is about the boring, important part: knowing when that happens and having a safe, automated way to respond.

## The data

I use the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) (Moro, Cortez and Rita, 2014, CC BY 4.0): 41,188 outbound calls by a retail bank selling term deposits, from May 2008 to November 2010, with whether the client subscribed. It also carries the macro indicators of the day (3-month Euribor, employment variation, consumer confidence).

That window runs straight through the 2008 financial crisis, which is why I picked it. Euribor falls from about 4.9% to under 1% and the subscription rate jumps from about 5% to over 40%, so a model trained on 2008 meets a different world in 2009. That is real drift, not a synthetic shift I injected.

- `make data` downloads the zip, reads out the one CSV, drops `duration` (call length is only known after the call, so it leaks the outcome), rebuilds the year from the row order and validates the result.
- Rows up to `2008-12` become the reference (training) set, 27,690 rows. Rows from `2009-03` onwards, 13,498 rows, are replayed later as production traffic.
- `make profile` writes [reports/data_profile.md](reports/data_profile.md) with rows, subscription rate and Euribor per month.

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
make data    # download, clean and split the dataset into data/processed (about 1 MB download)
make profile # per-month profile in reports/data_profile.md
make test    # run the tests
make lint    # ruff + mypy
```
