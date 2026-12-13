
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import torch

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.training.train_log_target import prepare_data
from src.tracking.mlflow_utils import setup_mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RUN_ID = "ff929062d21844518b65df8f557859b8"


def main():
    setup_mlflow()

    print("Loading log-target model...")

    model_uri = f"runs:/{RUN_ID}/asteroid_regressor"
    model = mlflow.pytorch.load_model(model_uri)
    model.eval()

    print("Preparing test dataset...")

    data = prepare_data()

    X_test = torch.tensor(
        data["X_test"],
        dtype=torch.float32,
    )

    y_test = data["y_test"]

    print("Generating predictions...")

    with torch.no_grad():
        log_predictions = (
            model(X_test).squeeze(1).numpy()
        )

    predictions = np.expm1(log_predictions)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    print("\nLOG-TARGET MODEL TEST RESULTS")
    print("-----------------------------")
    print(f"MAE:  {mae:.6f}")
    print(f"MSE:  {mse:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R2:   {r2:.6f}")

    report = f"""
COSMICWATCH LOG-TARGET MODEL EVALUATION

Run ID: {RUN_ID}

Features:
dist, dist_min, dist_max, h, year, month, day

Target transformation:
log1p(v_rel)

Inverse transformation:
expm1(prediction)

Test Samples: {len(y_test)}

MAE:  {mae:.6f}
MSE:  {mse:.6f}
RMSE: {rmse:.6f}
R2:   {r2:.6f}
"""

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_path = (
        reports_dir / "log_target_model_evaluation.txt"
    )

    report_path.write_text(
        report,
        encoding="utf-8",
    )

    with mlflow.start_run(run_id=RUN_ID):
        mlflow.log_metrics({
            "test_mae_original_scale": mae,
            "test_mse_original_scale": mse,
            "test_rmse_original_scale": rmse,
            "test_r2_original_scale": r2,
        })

    print(f"\nReport saved: {report_path}")
    print("Log-target model evaluation completed.")


if __name__ == "__main__":
    main()
