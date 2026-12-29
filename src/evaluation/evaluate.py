
from pathlib import Path

import numpy as np
import mlflow
import mlflow.pytorch

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.data.preprocessing import prepare_data
from src.tracking.mlflow_utils import (
    setup_mlflow,
    EXPERIMENT_NAME,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = PROJECT_ROOT / "reports" / "evaluation_report.txt"


def evaluate_model():
    """Evaluate the latest MLflow model on the untouched test set."""
    
    # Connect to MLflow and finds latest training run
    setup_mlflow()

    # Retrieve the latest completed training run
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME],
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )

    if runs.empty:
        raise RuntimeError("No MLflow training runs found.")

    run_id = runs.iloc[0]["run_id"]

    print("Loading MLflow run:", run_id)

    # Load the saved model
    model_uri = f"runs:/{run_id}/asteroid_regressor"
    model = mlflow.pytorch.load_model(model_uri)

    # Recreate the exact deterministic data split and scaler
    data = prepare_data()

    X_test = data["X_test"]
    y_test = data["y_test"]

    import torch

    X_tensor = torch.tensor(
        X_test,
        dtype=torch.float32,
    )

    # Predict velocity for test data in the evaluation mode
    model.eval()

    with torch.no_grad():
        predictions = model(X_tensor).numpy().flatten()

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    metrics = {
        "test_mae": float(mae),
        "test_mse": float(mse),
        "test_rmse": float(rmse),
        "test_r2": float(r2),
    }

    # Log test metrics to the original training run
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metrics)

    # Save evaluation report
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write("COSMICWATCH - PYTORCH EVALUATION REPORT\n")
        file.write("=" * 45 + "\n\n")
        file.write(f"MLflow Run ID: {run_id}\n")
        file.write(f"Test Records: {len(y_test)}\n\n")

        for name, value in metrics.items():
            file.write(f"{name}: {value:.6f}\n")

    print("\nTEST RESULTS")
    print("=" * 35)

    for name, value in metrics.items():
        print(f"{name.upper()}: {value:.6f}")

    print("\nEvaluation completed.")
    print("Metrics logged to MLflow.")
    print("Report saved:", REPORT_PATH)

    return metrics


if __name__ == "__main__":
    evaluate_model()
