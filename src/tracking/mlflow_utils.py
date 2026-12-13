
from pathlib import Path

import mlflow


# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRACKING_DIR = PROJECT_ROOT / "mlruns"
DATABASE_PATH = PROJECT_ROOT / "mlflow.db"

EXPERIMENT_NAME = "CosmicWatch-PyTorch-Regression"


def setup_mlflow():
    """Configure the local MLflow tracking environment."""

    TRACKING_DIR.mkdir(parents=True, exist_ok=True)

    tracking_uri = f"sqlite:///{DATABASE_PATH.as_posix()}"

    mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(EXPERIMENT_NAME)

    return tracking_uri
