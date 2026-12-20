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

## The model and the registry

The model is intentionally plain: one-hot encoding plus scikit-learn's `HistGradientBoostingClassifier`, predicting the probability that a client subscribes. The interesting part is the lifecycle around it.

- `make train` trains on the first 80% of the reference period (in time order) and scores the last 20%. It logs parameters, holdout metrics, the model and the exact training rows to MLflow, registers a new version of `bank-term-deposit`, and gives it the `champion` alias if no champion exists yet. It never replaces an existing champion: that is the retrain job's call, and it needs evidence.
- The training rows are stored with each version (`reference/reference.parquet`) because they become the drift baseline for that version.
- `make backtest` scores the frozen champion on every production month and writes [reports/backtest.md](reports/backtest.md).
- `make mlflow-ui` opens the MLflow UI on http://localhost:5000 to browse runs, versions and aliases.

An honest note on the first model: its time-ordered holdout ROC AUC is only about 0.44. In 2008 almost nobody had been contacted before, so there is little customer-level signal, and the macro features are constant within a month, so the trees learn the month rather than anything that carries forward. A random split would have reported about 0.59 and hidden that. I keep this weak starting point on purpose: it is realistic for a new campaign with little history, and it is exactly the kind of model that monitoring should catch.

## Serving, logging and drift checks

- `make serve` starts the FastAPI service (OpenAPI docs at http://localhost:8000/docs). It serves whichever version holds the `champion` alias and asks the registry every 60 seconds whether that has changed, so a promotion reaches the API without a restart.
- Endpoints: `POST /predict`, `POST /predict/batch`, `POST /feedback` (actual outcomes, which arrive later), `GET /model`, `GET /monitoring/summary`, `GET /monitoring/report` (the latest Evidently HTML report) and `GET /health`.
- Every prediction is written to MongoDB (`mlops_monitored_model.predictions`) with its inputs, score and model version. When the outcome arrives through `/feedback` it is added to the same document. If MongoDB is down the API still scores, returns `prediction_id: null` and logs the error, so an outage is visible rather than silent.
- `make simulate PERIODS="2009-03 2009-04"` replays production months against the API and then sends the true outcomes back as feedback.
- `make monitor` compares the latest window of logged inputs with the champion's own training rows using Evidently, measures live ROC AUC on labelled predictions, stores the result in `monitoring_runs` and writes `reports/drift/latest.html`.

What I learnt tuning the drift check on this data: most columns take only a handful of values (the macro indicators hold one value per month, `pdays` is 999 for almost everyone). Normed Wasserstein and PSI over-react to that, so even a random sample of the training rows looked drifted. Treating those columns as categories with Jensen-Shannon distance fixed it: a training sample now shows 0% drift while production windows show 70 to 90%. I also leave `month` and `day_of_week` out of the check because they change by design.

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
make train   # train, log to MLflow (sqlite:///mlflow.db) and register the champion
make backtest # how the frozen champion scores month by month
make mongo   # MongoDB in Docker on localhost:27017
make serve   # API on http://localhost:8000 (second terminal)
make simulate PERIODS="2009-03 2009-04"   # replay two months of traffic (third terminal)
make monitor # drift + live performance check
make test    # run the tests
make lint    # ruff + mypy
```
