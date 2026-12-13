
from pathlib import Path

import mlflow
import mlflow.pytorch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data.preprocessing import load_dataset
from src.tracking.mlflow_utils import setup_mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"

RUN_ID = "6b12d69afbae4f8f877c13419a5c513b"
RANDOM_STATE = 42

FEATURE_COLUMNS = [
    "dist",
    "dist_min",
    "dist_max",
    "h",
    "year",
    "month",
    "day",
]

TARGET_COLUMN = "v_rel"


def prepare_test_data():
    df = load_dataset()

    X = df[FEATURE_COLUMNS]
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

    test_df = df.loc[X_test.index].copy()

    return X_test_scaled, y_test.to_numpy(), test_df


def save_scatter_plot(
    x,
    y,
    xlabel,
    ylabel,
    title,
    output_path,
):
    plt.figure(figsize=(9, 6))

    plt.scatter(
        x,
        y,
        alpha=0.65,
    )

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main():
    setup_mlflow()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading baseline model...")

    model_uri = f"runs:/{RUN_ID}/asteroid_regressor"
    model = mlflow.pytorch.load_model(model_uri)
    model.eval()

    print("Preparing test data...")

    X_test, y_test, test_df = prepare_test_data()

    X_tensor = torch.tensor(
        X_test,
        dtype=torch.float32,
    )

    print("Generating predictions...")

    with torch.no_grad():
        predictions = model(X_tensor).squeeze(1).numpy()

    test_df["predicted_v_rel"] = predictions
    test_df["residual"] = y_test - predictions
    test_df["absolute_error"] = np.abs(
        test_df["residual"]
    )

    print("\nERROR ANALYSIS SUMMARY")
    print("----------------------")

    print(
        f"Test observations: {len(test_df)}"
    )

    print(
        f"Mean absolute error: "
        f"{test_df['absolute_error'].mean():.4f}"
    )

    print(
        f"Median absolute error: "
        f"{test_df['absolute_error'].median():.4f}"
    )

    print(
        f"Maximum absolute error: "
        f"{test_df['absolute_error'].max():.4f}"
    )

    print("\nLARGEST 20 PREDICTION ERRORS")
    print("----------------------------")

    largest_errors = test_df.sort_values(
        "absolute_error",
        ascending=False,
    ).head(20)

    display_columns = [
        "v_rel",
        "predicted_v_rel",
        "residual",
        "absolute_error",
        "h",
        "dist",
        "dist_min",
        "dist_max",
        "year",
        "month",
        "day",
    ]

    print(
        largest_errors[display_columns].to_string(
            index=False
        )
    )

    largest_errors[display_columns].to_csv(
        REPORTS_DIR / "largest_error_feature_analysis.csv",
        index=False,
    )

    print("\nGenerating feature error plots...")

    save_scatter_plot(
        test_df["v_rel"],
        test_df["absolute_error"],
        "Actual Relative Velocity",
        "Absolute Prediction Error",
        "Prediction Error vs Actual Relative Velocity",
        REPORTS_DIR / "error_vs_actual_velocity.png",
    )

    save_scatter_plot(
        test_df["h"],
        test_df["absolute_error"],
        "Absolute Magnitude (h)",
        "Absolute Prediction Error",
        "Prediction Error vs Absolute Magnitude",
        REPORTS_DIR / "error_vs_h.png",
    )

    save_scatter_plot(
        test_df["dist_min"],
        test_df["absolute_error"],
        "Minimum Orbit Distance (dist_min)",
        "Absolute Prediction Error",
        "Prediction Error vs Minimum Distance",
        REPORTS_DIR / "error_vs_dist_min.png",
    )

    print("\nFEATURE CORRELATION WITH ABSOLUTE ERROR")
    print("---------------------------------------")

    correlation = (
        test_df[FEATURE_COLUMNS + ["absolute_error"]]
        .corr(numeric_only=True)["absolute_error"]
        .drop("absolute_error")
        .sort_values(key=abs, ascending=False)
    )

    print(correlation.to_string())

    correlation.to_csv(
        REPORTS_DIR / "error_feature_correlations.csv",
        header=["correlation_with_absolute_error"],
    )

    print("\nError feature analysis completed.")
    print(f"Reports saved in: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
