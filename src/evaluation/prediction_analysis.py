
from pathlib import Path

import mlflow
import mlflow.pytorch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data.preprocessing import prepare_data
from src.tracking.mlflow_utils import setup_mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"

BASELINE_RUN_ID = "6b12d69afbae4f8f877c13419a5c513b"


def load_baseline_model():

    setup_mlflow()

    model_uri = f"runs:/{BASELINE_RUN_ID}/asteroid_regressor"

    model = mlflow.pytorch.load_model(model_uri)
    model.eval()

    return model


def generate_predictions(model, data):

    X_test = torch.tensor(
        data["X_test"],
        dtype=torch.float32,
    )

    with torch.no_grad():
        predictions = model(X_test).numpy().flatten()

    actual = data["y_test"]

    residuals = actual - predictions

    return actual, predictions, residuals


def create_diagnostic_plots(actual, predictions, residuals):

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(19, 5))

    axes[0].scatter(actual, predictions, alpha=0.6)

    minimum = min(actual.min(), predictions.min())
    maximum = max(actual.max(), predictions.max())

    axes[0].plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        label="Ideal Prediction",
    )

    axes[0].set_title("Actual vs. Predicted")
    axes[0].set_xlabel("Actual Relative Velocity")
    axes[0].set_ylabel("Predicted Relative Velocity")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(
        residuals,
        bins=30,
        edgecolor="black",
    )

    axes[1].axvline(
        0,
        linestyle="--",
        label="Zero Error",
    )

    axes[1].set_title("Residual Distribution")
    axes[1].set_xlabel("Residual (Actual - Predicted)")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].scatter(
        predictions,
        residuals,
        alpha=0.6,
    )

    axes[2].axhline(
        0,
        linestyle="--",
        label="Zero Error",
    )

    axes[2].set_title("Residuals vs. Predicted")
    axes[2].set_xlabel("Predicted Relative Velocity")
    axes[2].set_ylabel("Residual")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(
        "CosmicWatch - Baseline Prediction Diagnostics",
        fontsize=15,
    )

    fig.tight_layout()

    output_path = REPORTS_DIR / "baseline_prediction_diagnostics.png"

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()

    print("Diagnostic plots saved:", output_path)


def save_largest_errors(actual, predictions, residuals):

    results = pd.DataFrame({
        "test_record": np.arange(1, len(actual) + 1),
        "actual_v_rel": actual,
        "predicted_v_rel": predictions,
        "residual": residuals,
        "absolute_error": np.abs(residuals),
    })

    results = results.sort_values(
        "absolute_error",
        ascending=False,
    )

    output_path = REPORTS_DIR / "baseline_largest_errors.csv"

    results.head(10).to_csv(
        output_path,
        index=False,
    )

    print("\nTOP 10 LARGEST PREDICTION ERRORS")
    print("=" * 45)
    print(results.head(10).to_string(index=False))

    print("\nCSV saved:", output_path)


def analyze_baseline():

    print("Loading baseline model...")

    model = load_baseline_model()
    data = prepare_data()

    actual, predictions, residuals = generate_predictions(
        model,
        data,
    )

    mae = mean_absolute_error(actual, predictions)
    mse = mean_squared_error(actual, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(actual, predictions)

    print("\nBASELINE DIAGNOSTIC METRICS")
    print("=" * 40)
    print(f"MAE:  {mae:.6f}")
    print(f"MSE:  {mse:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R2:   {r2:.6f}")

    create_diagnostic_plots(
        actual,
        predictions,
        residuals,
    )

    save_largest_errors(
        actual,
        predictions,
        residuals,
    )

    print("\nBASELINE PREDICTION ANALYSIS COMPLETED")


if __name__ == "__main__":
    analyze_baseline()
