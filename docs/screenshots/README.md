# Screenshots

| File | Status | What it should show |
| --- | --- | --- |
| `dashboard.png` | Included (in-memory preview, six months of 2010 traffic) | The dashboard at http://localhost:8000. Retake after `make demo-live` so the history covers all 19 months |
| `mlflow-registry.png` | To capture | MLflow UI (`make mlflow-ui`), Models, `bank-term-deposit`: the version list with the `champion` and `challenger` aliases |
| `mlflow-version-tags.png` | To capture | One promoted version showing its tags: `trigger`, `parent_version`, `trained_until`, `new_labelled_rows` |
| `mlflow-runs-compare.png` | To capture | The experiment's runs compared on `holdout_roc_auc` and `champion_roc_auc` |
| `evidently-report.png` | To capture | http://localhost:8000/monitoring/report, the per-column drift table with Euribor and the other macro columns flagged |
| `api-docs.png` | To capture | http://localhost:8000/docs with the `/predict` example request expanded |
| `mongo-prediction.png` | To capture | MongoDB Compass or `mongosh`: one document in `mlops_monitored_model.predictions` with its `outcome` filled in |
| `actions-ci.png` | To capture | The `CI` workflow run on GitHub with the `end-to-end` job green and the retrain step executed |
| `actions-monitor.png` | To capture | A `Monitor and retrain` run summary (needs the secrets from NEXT_STEPS.md) |
