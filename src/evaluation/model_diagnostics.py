
from pathlib import Path

import mlflow
import mlflow.pytorch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data.preprocessing import load_dataset
from src.tracking.mlflow_utils import setup_mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"

RANDOM_STATE = 42
TARGET_COLUMN = "v_rel"

MODELS = {
    "Baseline": {
        "run_id": "6b12d69afbae4f8f877c13419a5c513b",
        "features": [
            "dist", "dist_min", "dist_max", "h",
            "year", "month", "day",
        ],
    },
    "Optuna": {
        "run_id": "33676e6c83e54c54a5c83058462b6e52",
        "features": [
            "dist", "dist_min", "dist_max", "h",
            "year", "month", "day",
        ],
    },
    "Reduced": {
        "run_id": "e5c1e6c218f0493ea391662628b15bd8",
        "features": ["h", "dist_min", "day", "month"],
    },
}


def prepare_test_data(features):
    df = load_dataset()

    X = df[features]
    y = df[TARGET_COLUMN]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
    )

    scaler = StandardScaler()
    scaler.fit(X_train)

    X_test_scaled = scaler.transform(X_test)

    return X_test_scaled, y_test.to_numpy()


def main():
    setup_mlflow()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    results = {}

    print("Starting model diagnostics...")

    for model_name, config in MODELS.items():
        print(f"\nLoading {model_name} model...")

        model_uri = f"runs:/{config['run_id']}/asteroid_regressor"
        model = mlflow.pytorch.load_model(model_uri)
        model.eval()

        X_test, y_test = prepare_test_data(config["features"])

        X_tensor = torch.tensor(
            X_test,
            dtype=torch.float32,
        )

        with torch.no_grad():
            predictions = model(X_tensor).squeeze(1).numpy()

        residuals = y_test - predictions

        mae = mean_absolute_error(y_test, predictions)
        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, predictions)

        results[model_name] = {
            "actual": y_test,
            "predicted": predictions,
            "residuals": residuals,
            "mae": mae,
            "mse": mse,
            "rmse": rmse,
            "r2": r2,
        }

        print(
            f"{model_name}: "
            f"MAE={mae:.4f}, "
            f"RMSE={rmse:.4f}, "
            f"R2={r2:.4f}"
        )

    print("\nGenerating diagnostic plots...")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, (name, result) in zip(axes, results.items()):
        actual = result["actual"]
        predicted = result["predicted"]

        ax.scatter(actual, predicted, alpha=0.55)

        minimum = min(actual.min(), predicted.min())
        maximum = max(actual.max(), predicted.max())

        ax.plot(
            [minimum, maximum],
            [minimum, maximum],
            linestyle="--",
        )

        ax.set_title(f"{name}: Actual vs Predicted")
        ax.set_xlabel("Actual Relative Velocity")
        ax.set_ylabel("Predicted Relative Velocity")
        ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(
        REPORTS_DIR / "actual_vs_predicted_comparison.png",
        dpi=300,
    )
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, (name, result) in zip(axes, results.items()):
        ax.hist(
            result["residuals"],
            bins=30,
            alpha=0.75,
        )

        ax.axvline(0, linestyle="--")
        ax.set_title(f"{name}: Residual Distribution")
        ax.set_xlabel("Residual (Actual - Predicted)")
        ax.set_ylabel("Frequency")
        ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(
        REPORTS_DIR / "residual_distribution_comparison.png",
        dpi=300,
    )
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, (name, result) in zip(axes, results.items()):
        ax.scatter(
            result["predicted"],
            result["residuals"],
            alpha=0.55,
        )

        ax.axhline(0, linestyle="--")
        ax.set_title(f"{name}: Residuals vs Predicted")
        ax.set_xlabel("Predicted Relative Velocity")
        ax.set_ylabel("Residual")
        ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(
        REPORTS_DIR / "residuals_vs_predicted_comparison.png",
        dpi=300,
    )
    plt.close()

    print("\nAnalyzing prediction errors by velocity range...")

    velocity_bins = [0, 5, 10, 15, 20, 25, 40]

    range_results = []

    for name, result in results.items():
        df = pd.DataFrame({
            "actual": result["actual"],
            "predicted": result["predicted"],
        })

        df["absolute_error"] = (
            df["actual"] - df["predicted"]
        ).abs()

        df["velocity_range"] = pd.cut(
            df["actual"],
            bins=velocity_bins,
            include_lowest=True,
        )

        grouped = df.groupby(
            "velocity_range",
            observed=False,
        )

        for velocity_range, group in grouped:
            if len(group) == 0:
                continue

            range_results.append({
                "model": name,
                "velocity_range": str(velocity_range),
                "sample_count": len(group),
                "mae": group["absolute_error"].mean(),
            })

    range_df = pd.DataFrame(range_results)

    range_df.to_csv(
        REPORTS_DIR / "velocity_range_error_analysis.csv",
        index=False,
    )

    print("\nOVERALL MODEL COMPARISON")
    print("------------------------")

    for name, result in results.items():
        print(
            f"{name:10} "
            f"MAE: {result['mae']:.4f} | "
            f"RMSE: {result['rmse']:.4f} | "
            f"R2: {result['r2']:.4f}"
        )

    print("\nERROR BY ACTUAL VELOCITY RANGE")
    print("------------------------------")
    print(range_df.to_string(index=False))

    print("\nDiagnostics completed.")
    print(f"Reports saved in: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
