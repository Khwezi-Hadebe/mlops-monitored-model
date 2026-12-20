# Next steps (by hand)

Everything below needs a person, an account or software that was not available when this was built.

## 1. What was run and what was not

Run and passing on my machine:

- `make lint` (ruff, ruff format, mypy strict) and `make test` (63 tests).
- `make data`, `make profile`, `make train`, `make backtest` on the real dataset.
- `make demo`: the full loop over all 19 production months, which produced `reports/results.md`.
- The API with `uvicorn` against the real MLflow registry: `/health`, `/model`, `/predict`, `/monitoring/report` and the dashboard (screenshot in `docs/screenshots/dashboard.png`, taken with an in-memory prediction log).

Not run, because Docker was not running and MongoDB is not installed on this machine:

- [ ] Anything against a real MongoDB: `make mongo`, `make serve` with logging, `make simulate`, `make monitor`, `make retrain`, `make demo-live`. The same code paths were exercised with mongomock, which behaves like MongoDB for the queries used here, but it is still worth one real run.
- [ ] `docker build` of the `Dockerfile` and `docker compose --profile full up --build`.
- [ ] Both GitHub Actions workflows. They have not run on GitHub yet.

## 2. Run the live path once

1. Start Docker Desktop.
2. In the project folder:

   ```bash
   make setup
   make data
   make mongo
   make demo-live      # about 6 minutes; logs every prediction to the real MongoDB
   make serve          # then open http://localhost:8000
   ```

3. Check that `reports/results.md` matches the README numbers (they should be identical, since the seed is fixed).
4. Optional: `docker compose --profile full up --build`, then `MLFLOW_TRACKING_URI=http://localhost:5000 make train` and open http://localhost:5000 and http://localhost:8000.

## 3. GitHub

1. Push the five commits one at a time, as planned.
2. After the first push, open the Actions tab and check that `CI` passes, including the `end-to-end` job (it downloads the data, so it needs the UCI site to be up).
3. The `Monitor and retrain` workflow will run daily and skip with a notice until the secrets below exist. That is expected.

## 4. Optional: make the scheduled trigger real

Only if you want the daily workflow to act on a live system. Both have free tiers, but they need sign-ups:

- [ ] `MONGODB_URI`: create a free MongoDB Atlas cluster, a database user and an IP access rule, then add the `mongodb+srv://...` connection string as a repository secret.
- [ ] `MLFLOW_TRACKING_URI`: a reachable MLflow tracking server with the model registry and artifact serving (`mlflow server --serve-artifacts`, for example on a small VM with PostgreSQL as the backend store). Add its URL as a repository secret.
- [ ] Point a running API at the same two locations so traffic is actually being logged.

Never commit either value; `.env` is git-ignored.

## 5. Screenshots to capture

See [docs/screenshots/README.md](docs/screenshots/README.md) for the list and what each should show. Retake `dashboard.png` after `make demo-live` so it reflects the full run.
