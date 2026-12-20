"""Everything that talks to MLflow: logging runs, registering versions, aliases and loading.

Each registered version stores the exact rows it was trained on as a run artifact. The drift
monitor compares live traffic against that reference, so after a retrain the baseline moves
with the model instead of staying pinned to the original training set.
"""

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mlflow
import pandas as pd
import sklearn
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.pipeline import Pipeline

from bank_mlops.config import Settings
from bank_mlops.data import FEATURES
from bank_mlops.model import Metrics, TrainedModel, predict_proba

log = logging.getLogger(__name__)

MODEL_ARTIFACT = "model"
REFERENCE_ARTIFACT = "reference/reference.parquet"
# MLflow saves scikit-learn models with skops, which only loads types it is told to trust.
# The tree predictor below is created by our own training code, never by an outside file.
PIP_REQUIREMENTS = [f"scikit-learn=={sklearn.__version__}", f"pandas=={pd.__version__}"]
TRUSTED_TYPES = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]


@dataclass(frozen=True)
class RegisteredVersion:
    """The registry facts the rest of the code needs about one model version."""

    name: str
    version: str
    run_id: str
    tags: dict[str, str]

    @property
    def uri(self) -> str:
        return f"models:/{self.name}/{self.version}"


def client(settings: Settings) -> MlflowClient:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    return MlflowClient(tracking_uri=settings.mlflow_tracking_uri)


def register(
    settings: Settings,
    trained: TrainedModel,
    *,
    run_name: str,
    tags: dict[str, str],
    extra_metrics: Metrics | None = None,
) -> RegisteredVersion:
    """Log params, metrics, the reference rows and the model, and register a new version."""
    client(settings)
    mlflow.set_experiment(settings.mlflow_experiment)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(tags)
        mlflow.log_params(_model_params(trained.pipeline))
        mlflow.log_param("train_rows", len(trained.train))
        mlflow.log_metrics({f"holdout_{k}": v for k, v in trained.holdout_metrics.items()})
        if extra_metrics:
            mlflow.log_metrics(extra_metrics)
        _log_reference(trained.train)

        example = trained.train[FEATURES].head(5)
        model_info = mlflow.sklearn.log_model(
            sk_model=trained.pipeline,
            name=MODEL_ARTIFACT,
            signature=infer_signature(example, predict_proba(trained.pipeline, example)),
            input_example=example,
            registered_model_name=settings.registered_model_name,
            skops_trusted_types=TRUSTED_TYPES,
            # Listing requirements explicitly skips MLflow's slow dependency inference.
            pip_requirements=PIP_REQUIREMENTS,
        )
    version = str(model_info.registered_model_version)
    for key, value in tags.items():
        client(settings).set_model_version_tag(settings.registered_model_name, version, key, value)
    log.info("Registered %s v%s (run %s)", settings.registered_model_name, version, run.info.run_id)
    return get_version(settings, version)


def get_version(settings: Settings, version: str) -> RegisteredVersion:
    mv = client(settings).get_model_version(settings.registered_model_name, version)
    return _to_registered(mv)


def get_by_alias(settings: Settings, alias: str) -> RegisteredVersion | None:
    """The version currently holding `alias`, or None if the model or alias does not exist."""
    try:
        mv = client(settings).get_model_version_by_alias(settings.registered_model_name, alias)
    except MlflowException:
        return None
    return _to_registered(mv)


def set_alias(settings: Settings, alias: str, version: str) -> None:
    client(settings).set_registered_model_alias(settings.registered_model_name, alias, version)
    log.info("Alias @%s now points at version %s", alias, version)


def load_pipeline(settings: Settings, version: RegisteredVersion) -> Pipeline:
    """Load the scikit-learn pipeline for a registered version."""
    client(settings)
    pipeline: Pipeline = mlflow.sklearn.load_model(version.uri)
    return pipeline


def load_reference(settings: Settings, version: RegisteredVersion) -> pd.DataFrame:
    """The training rows stored with a version, used as the drift baseline."""
    client(settings)
    with tempfile.TemporaryDirectory() as tmp:
        path = mlflow.artifacts.download_artifacts(
            run_id=version.run_id, artifact_path=REFERENCE_ARTIFACT, dst_path=tmp
        )
        return pd.read_parquet(path)


def holdout_metrics(settings: Settings, version: RegisteredVersion) -> Metrics:
    """The holdout metrics logged with a version's training run."""
    run = client(settings).get_run(version.run_id)
    prefix = "holdout_"
    return {k.removeprefix(prefix): v for k, v in run.data.metrics.items() if k.startswith(prefix)}


def _to_registered(mv: ModelVersion) -> RegisteredVersion:
    return RegisteredVersion(mv.name, str(mv.version), mv.run_id or "", dict(mv.tags))


def _log_reference(train: pd.DataFrame) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(REFERENCE_ARTIFACT).name
        train.to_parquet(path, index=False)
        mlflow.log_artifact(str(path), artifact_path=str(Path(REFERENCE_ARTIFACT).parent))


def _model_params(pipeline: Pipeline) -> dict[str, object]:
    params = pipeline.named_steps["classify"].get_params()
    keys = ["learning_rate", "max_iter", "max_leaf_nodes", "l2_regularization", "random_state"]
    return {key: params[key] for key in keys}
