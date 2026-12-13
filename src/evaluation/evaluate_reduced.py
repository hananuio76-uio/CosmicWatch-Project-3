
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

from src.training.train_reduced import prepare_data
from src.tracking.mlflow_utils import setup_mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RUN_ID = "e5c1e6c218f0493ea391662628b15bd8"

def main():
    setup_mlflow()

    print("Loading reduced-feature model...")

    model_uri = f"runs:/{RUN_ID}/asteroid_regressor"
    model = mlflow.pytorch.load_model(model_uri)
    model.eval()

    print("Preparing test dataset...")

    data = prepare_data()

    X_test = torch.tensor(
        data["X_test"],
        dtype=torch.float32
    )

    y_test = data["y_test"]

    print("Generating predictions...")

    with torch.no_grad():
        predictions = model(X_test).squeeze(1).numpy()

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    print("\nREDUCED MODEL TEST RESULTS")
    print("--------------------------")
    print(f"MAE:  {mae:.6f}")
    print(f"MSE:  {mse:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R2:   {r2:.6f}")

    report = f"""
COSMICWATCH REDUCED MODEL EVALUATION

Run ID: {RUN_ID}

Features:
h, dist_min, day, month

Test Samples: {len(y_test)}

MAE:  {mae:.6f}
MSE:  {mse:.6f}
RMSE: {rmse:.6f}
R2:   {r2:.6f}
"""

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_path = reports_dir / "reduced_model_evaluation.txt"
    report_path.write_text(report, encoding="utf-8")

    with mlflow.start_run(run_id=RUN_ID):
        mlflow.log_metrics({
            "test_mae": mae,
            "test_mse": mse,
            "test_rmse": rmse,
            "test_r2": r2,
        })

    print(f"\nReport saved: {report_path}")
    print("Reduced model evaluation completed.")


if __name__ == "__main__":
    main()
