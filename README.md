# Monitored model in production

A complete, small MLOps loop around one model. A term deposit propensity model is trained and registered in the MLflow model registry, served by FastAPI, and every prediction is logged to MongoDB. Evidently checks the logged traffic for drift, outcomes flow back as feedback, and a GitHub Actions workflow retrains a challenger and promotes it only when it beats the champion on recent traffic.

![Monitoring dashboard](docs/screenshots/dashboard.png)

*The dashboard served by the API at `/`, here after replaying six months of 2010 traffic.*

## The problem and why it matters

Most models I have seen do not fail loudly on day one. They fail quietly months later, because the world they were trained on has moved. Interest rates change, the economy turns, a bank starts calling a different kind of client, and the model keeps producing confident scores that are no longer true.

This matters a lot in South Africa. Banks, insurers and lenders here run large outbound call centres for savings products, funeral cover and credit, and they increasingly use a model to rank who to call. The repo rate shows how fast the ground shifts: the SARB cut it from 6.5% to 3.5% in 2020 and then raised it to 8.25% by 2023. A propensity model trained in one of those rate regimes ends up scoring clients in another. Every wasted call costs agent time, and under POPIA and the Consumer Protection Act an unwanted marketing call is also a compliance and reputation risk. Model risk teams rightly ask two questions of any model in production: how would you know it has stopped working, and what would you do about it?

This project is my answer to those two questions in working code.

## The data

I use the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) (Moro, Cortez and Rita, 2014, CC BY 4.0): 41,188 outbound calls by a retail bank selling term deposits, from May 2008 to November 2010, with whether the client subscribed. Each row also carries the macro indicators of the day (3-month Euribor, employment variation, consumer confidence).

The window runs straight through the 2008 financial crisis, which is why I picked it. Euribor falls from about 4.9% to under 1% and the subscription rate jumps from about 5% to over 40%. A model trained on 2008 meets a different world in 2009. That is real drift, not a shift I injected.

- `make data` downloads the zip, reads out the one CSV it needs, drops `duration` (call length is only known after the call, so it leaks the outcome), rebuilds the year from the row order and validates the result.
- Rows up to `2008-12` become the reference (training) set: 27,690 rows. Rows from `2009-03` onwards, 13,498 rows, are replayed later as production traffic, one month at a time.
- `make profile` writes [reports/data_profile.md](reports/data_profile.md) with rows, subscription rate and Euribor per month.

## Architecture

```mermaid
flowchart LR
    subgraph Data
        UCI[(UCI Bank Marketing)] -->|make data| REF[Reference 2008]
        UCI --> PROD[Production 2009 to 2010]
    end

    subgraph Registry["MLflow"]
        RUNS[Runs: params, metrics, training rows]
        MR[(Model registry<br/>bank-term-deposit<br/>@champion @challenger)]
    end

    REF -->|make train| RUNS --> MR

    subgraph Service["FastAPI service"]
        API[POST /predict, /predict/batch]
        FB[POST /feedback]
        DASH[Dashboard at /]
    end

    MR -->|champion, refreshed every 60 s| API
    PROD -->|make simulate: replay calls| API
    PROD -->|outcomes arrive later| FB
    API -->|inputs, score, version| MONGO[(MongoDB<br/>predictions)]
    FB -->|outcome| MONGO

    subgraph Actions["GitHub Actions, daily 06:00 SAST"]
        MON[monitor job:<br/>Evidently drift + live ROC AUC]
        RT[retrain job:<br/>challenger vs champion]
    end

    MONGO --> MON
    MR -->|champion training rows| MON
    MON -->|retrain=true| RT
    MONGO -->|labelled traffic| RT
    RT -->|register, promote if better| MR
    MON --> RUNSDB[(MongoDB<br/>monitoring_runs)]
    RUNSDB --> DASH
```

One loop, in words:

1. `make train` fits the model on 2008, logs it to MLflow with its exact training rows and registers it as version 1 with the `champion` alias.
2. The API serves whichever version holds `@champion`. Each request is scored and written to MongoDB with its inputs and the model version.
3. Outcomes arrive later through `/feedback` and are attached to the original prediction document.
4. The monitor compares the latest window of inputs with the champion's own training rows (Evidently) and measures live ROC AUC on labelled predictions. Either can raise an alarm. A retrain is only recommended once enough new labelled rows exist to learn from.
5. The retrain job trains a challenger on the champion's rows plus the new labelled traffic, holds back the newest 20% of that traffic, and scores both models on it. The challenger gets `@challenger`; it takes `@champion` only if its ROC AUC is at least as good.
6. The API notices the alias move within a minute and starts serving the new version, with no restart.

## Tech stack

| Area | Choice | Why |
| --- | --- | --- |
| Language and tooling | Python 3.12, uv, ruff, mypy (strict), pytest | Pinned, reproducible, typed |
| Model | scikit-learn `HistGradientBoostingClassifier` with one-hot encoding | Plain on purpose; the project is about the lifecycle |
| Tracking and registry | MLflow 3.18 (SQLite locally, any tracking server in CI) | Versions, aliases, lineage tags, stored training rows |
| Serving | FastAPI + Uvicorn, Pydantic schemas | Validation, OpenAPI docs at `/docs` |
| Prediction log | MongoDB 8 (pymongo) | One document per prediction; the outcome is added later |
| Drift | Evidently 0.7 (`DataDriftPreset`) | Per-column drift scores and an HTML report |
| Automation | GitHub Actions | Scheduled monitor job and conditional retrain job |
| Dashboard | Static HTML, CSS and vanilla JS served by FastAPI | No build step; palette in one tokens file |
| Containers | Dockerfile, Docker Compose | MongoDB alone, or MongoDB + MLflow server + API |

Two pins worth knowing about: pandas stays on 2.x because Evidently 0.7 imports pandas internals that pandas 3 removed, and `cryptography` is pinned to 48.0.1 because newer releases ship no Intel macOS wheels.

## Services and databases

| Service | Where | What it holds |
| --- | --- | --- |
| MongoDB | `mongodb://localhost:27017` (`make mongo`), database `mlops_monitored_model` | `predictions`: one document per prediction (unique index on `prediction_id`, index on `logged_at`). `monitoring_runs`: one document per monitor check |
| MLflow | `sqlite:///mlflow.db` plus `mlruns/` in the project folder (`make mlflow-ui` to browse) | Experiment `bank-term-deposit`, registered model `bank-term-deposit` with aliases `champion` and `challenger` |

PostgreSQL is not used in this project. Both locations are configurable through `.env` (see [.env.example](.env.example)); nothing in the repo is a real credential.

An example prediction document:

```json
{
  "prediction_id": "34d472ab98cc...", "logged_at": "2026-12-20T07:57:16Z", "model_version": "12",
  "score": 0.3969, "will_subscribe": false, "source": "api",
  "features": {"age": 67, "job": "retired", "poutcome": "success", "euribor3m": 1.3, "...": "..."},
  "outcome": 1, "outcome_at": "2026-12-20T07:57:17Z"
}
```

## How to run it locally

Prerequisites: [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 for you), `make`, and Docker Desktop for the MongoDB steps.

### 1. Set up and get the data

```bash
make setup      # uv sync (Python 3.12) and create .env from .env.example
make data       # download (about 1 MB), clean, validate and split into data/processed
make test       # 63 tests, no services or downloads needed
```

### 2. The whole loop in one command, no Docker needed

```bash
make demo
```

This resets the local MLflow registry, trains version 1, then replays all 19 production months through the real API code. After each month it runs the monitor and, when recommended, the retrain. Predictions go to an in-memory MongoDB stand-in (mongomock), so nothing else has to be running. It takes about five minutes and writes [reports/results.md](reports/results.md). Browse what it registered with `make mlflow-ui`.

### 3. The same loop step by step, against a real MongoDB

```bash
make mongo                     # MongoDB 8 in Docker on localhost:27017
make train                     # register version 1 as champion (skip if you ran make demo)
make serve                     # in a second terminal: API and dashboard on http://localhost:8000

make simulate PERIODS="2009-03 2009-04"   # replay two months, then send the outcomes back
make monitor                   # drift + live performance; writes reports/drift/latest.html
make retrain REASON="manual"   # challenger vs champion; promotes only if better
make simulate PERIODS="2009-05"           # the API picks up a promoted champion within 60 s
```

Open http://localhost:8000 for the dashboard, http://localhost:8000/docs for the API and http://localhost:8000/monitoring/report for the latest Evidently report. `make demo-live` runs the whole replay against the real MongoDB, which fills the dashboard with every month.

### 4. Everything in containers

```bash
docker compose --profile full up --build    # MongoDB, MLflow server on :5000, API on :8000
MLFLOW_TRACKING_URI=http://localhost:5000 make train
```

## GitHub Actions

- [ci.yml](.github/workflows/ci.yml) runs on every push: lint, type-check and tests, then an end-to-end job with a real MongoDB service container. It downloads the data, trains, starts the API, replays two months, runs the monitor, and runs the retrain step only if the monitor's `retrain` output is `true`. No accounts or secrets are needed.
- [monitor-and-retrain.yml](.github/workflows/monitor-and-retrain.yml) is the production trigger. It runs daily at 04:00 UTC (06:00 in South Africa) and on demand. The `monitor` job writes `retrain=true|false` to `$GITHUB_OUTPUT`; the `retrain` job runs only when that is true or when `force_retrain` is ticked. It needs two repository secrets, `MONGODB_URI` and `MLFLOW_TRACKING_URI`; without them it skips with a notice instead of failing.

## Results

From `make demo` (full table in [reports/results.md](reports/results.md)). Each month's traffic is scored by the model that was actually serving at the time and compared with the frozen version 1 on the same rows.

| System | Row-weighted ROC AUC | Row-weighted Brier score (lower is better) |
| --- | --- | --- |
| Frozen v1, nobody watching | 0.522 | 0.218 |
| Monitored, retrained when the monitor said so | 0.597 | 0.166 |

Across 19 months the monitor recommended 11 retrains and 7 challengers were promoted (v1 through to v12).

What I take from it:

1. **The frozen model never recovers.** It keeps predicting a subscription rate of about 6% while the real rate climbs past 50%, so its Brier score climbs to 0.40 to 0.51 in 2010 and its monthly ROC AUC stays between 0.38 and 0.68. See [reports/backtest.md](reports/backtest.md).
2. **The monitored system adapts.** In 2010 the served model reaches a monthly ROC AUC of 0.61 to 0.82 and a Brier score of 0.20 to 0.33. Its mean score follows the real rate (0.54 against 0.58 in May 2010) instead of staying stuck at 6%.
3. **The promotion gate earns its place.** 4 of the 11 challengers scored worse than the champion on the newest traffic and were rejected. Retraining blindly on every alarm would have shipped a worse model four times.
4. **Labels, not drift, set the pace.** The first alarm came in March 2009, the very first month, but there were only 282 labelled rows, so the monitor waited a month for enough outcomes before retraining.
5. **Drift on its own is a poor trigger here.** The drift share never drops below 76%, even after retraining. The training window still holds a lot of 2008 rows and the macro indicators keep moving month to month, so the alarm stays on. What keeps the loop sensible is the combination of live ROC AUC, the minimum number of new labels and the promotion gate. In a real deployment I would also compare against a recent baseline, or alert on a change in drift rather than its level.
6. **The first model was weak from the start, and the time-based holdout said so.** Its holdout ROC AUC on the last 20% of 2008 is 0.44. In 2008 almost nobody had been contacted before, and the macro features are constant within a month, so the trees learn the month rather than anything that carries forward. A random split would have reported about 0.59 and hidden this.

Tuning the drift check taught me something too. Most columns here take only a handful of values: the macro indicators hold one value per month and `pdays` is 999 for nearly everyone. Normed Wasserstein and PSI over-react to that, and even a random sample of the training rows looked drifted. Treating those columns as categories with Jensen-Shannon distance fixed it: a sample of training rows now shows 0% drift. I leave `month` and `day_of_week` out because they change by design.

Limits I want to be upfront about: this is one public dataset replayed as traffic, so outcomes arrive instantly here, whereas a real bank waits weeks for them. The later months are small (128 to 311 rows), so monthly ROC AUC is noisy. The comparison is a single run with one seed.

## Project structure

```
src/bank_mlops/
  config.py          settings from environment variables and .env
  download.py        fetch the UCI archive and extract the one CSV
  data.py            clean, validate, rebuild the period, time split
  model.py           pipeline, time-ordered split, metrics
  registry.py        everything that talks to MLflow
  train.py           first training run and the frozen backtest
  storage.py         MongoDB prediction log and monitoring history
  drift.py           Evidently drift check and its column choices
  monitor.py         drift + live performance -> retrain decision
  retrain.py         challenger training and the promotion rule
  simulate.py        replay production months through the API
  demo.py            the whole loop month by month, plus the results report
  cli.py             `python -m bank_mlops <command>`
  api/               FastAPI app, schemas, champion refresh, dashboard (static/)
tests/               63 tests; MongoDB is mocked, MLflow uses a temporary SQLite file
reports/             data profile, frozen backtest, demo results
.github/workflows/   CI with an end-to-end run; scheduled monitor and retrain
```

## Design decisions

- **Each version carries its own baseline.** The training rows are stored with every registered version, so after a promotion the drift check compares against what the new model actually learnt from.
- **Aliases, not stages.** `@champion` and `@challenger` are MLflow aliases. Promotion is moving an alias, and rolling back is moving it back.
- **Logging fails open.** If MongoDB is down the API still scores, returns `prediction_id: null` and logs the error. Losing monitoring data is bad, but refusing to serve is worse, and the gap stays visible.
- **The dashboard is static files.** One HTML page, a script and two stylesheets (one of them the colour tokens), served by the same FastAPI app, so there is no separate frontend to build or deploy.

## Next steps

- Add a performance trigger based on a recent baseline window, and alert on changes in drift instead of its level.
- Add calibration (for example isotonic) as a separate, monitored step, since a call centre plans capacity from the expected uptake rate.
- Delay labels realistically in the replay (outcomes after 2 to 4 weeks) to see how much that slows recovery.
- Move the MLflow backend to PostgreSQL and host the tracking server so the scheduled workflow can run for real.
- Add a fairness view by age group and job, since the population being called changed a lot in 2009.

See [NEXT_STEPS.md](NEXT_STEPS.md) for what still needs doing by hand.
