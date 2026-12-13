
from pathlib import Path
import copy
import random

import mlflow
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data.preprocessing import load_dataset
from src.tracking.mlflow_utils import setup_mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"

SEEDS = [42, 123, 2024, 7, 99]

EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001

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

ARCHITECTURES = {
    "A_baseline": [64, 32],
    "B_wide": [128, 64],
    "C_deep": [128, 64, 32],
}


class FlexibleRegressor(nn.Module):
    def __init__(self, input_features, hidden_layers):
        super().__init__()

        layers = []
        previous_size = input_features

        for hidden_size in hidden_layers:
            layers.append(
                nn.Linear(previous_size, hidden_size)
            )
            layers.append(nn.ReLU())

            previous_size = hidden_size

        layers.append(
            nn.Linear(previous_size, 1)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def prepare_data(seed):
    df = load_dataset()

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=seed,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=seed,
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    return {
        "X_train": X_train_scaled,
        "X_val": X_val_scaled,
        "y_train": y_train.to_numpy(),
        "y_val": y_val.to_numpy(),
    }


def run_experiment(architecture_name, hidden_layers, seed):
    set_seed(seed)

    data = prepare_data(seed)

    X_train = torch.tensor(
        data["X_train"],
        dtype=torch.float32,
    )

    y_train = torch.tensor(
        data["y_train"],
        dtype=torch.float32,
    ).view(-1, 1)

    X_val = torch.tensor(
        data["X_val"],
        dtype=torch.float32,
    )

    y_val = torch.tensor(
        data["y_val"],
        dtype=torch.float32,
    ).view(-1, 1)

    train_dataset = TensorDataset(
        X_train,
        y_train,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model = FlexibleRegressor(
        input_features=len(FEATURE_COLUMNS),
        hidden_layers=hidden_layers,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    loss_function = nn.MSELoss()

    best_val_loss = float("inf")
    best_epoch = 0
    best_model_state = None

    run_name = f"architecture-{architecture_name}-seed-{seed}"

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "architecture": architecture_name,
            "hidden_layers": str(hidden_layers),
            "features": len(FEATURE_COLUMNS),
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "optimizer": "Adam",
            "loss_function": "MSE",
            "random_state": seed,
        })

        for epoch in range(EPOCHS):
            model.train()

            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()

                predictions = model(X_batch)

                loss = loss_function(
                    predictions,
                    y_batch,
                )

                loss.backward()
                optimizer.step()

            model.eval()

            with torch.no_grad():
                val_predictions = model(X_val)

                val_loss = loss_function(
                    val_predictions,
                    y_val,
                ).item()

            mlflow.log_metric(
                "validation_loss",
                val_loss,
                step=epoch + 1,
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch + 1

                best_model_state = copy.deepcopy(
                    model.state_dict()
                )

        best_val_rmse = np.sqrt(best_val_loss)

        mlflow.log_metrics({
            "best_validation_loss": best_val_loss,
            "best_validation_rmse": best_val_rmse,
            "best_epoch": best_epoch,
        })

    return {
        "architecture": architecture_name,
        "seed": seed,
        "hidden_layers": str(hidden_layers),
        "best_validation_rmse": best_val_rmse,
        "best_epoch": best_epoch,
    }


def main():
    setup_mlflow()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    print("Starting architecture experiments...")
    print(f"Seeds: {SEEDS}")

    for architecture_name, hidden_layers in ARCHITECTURES.items():
        print(f"\nArchitecture: {architecture_name}")
        print(f"Hidden layers: {hidden_layers}")

        for seed in SEEDS:
            print(f"Running seed {seed}...")

            result = run_experiment(
                architecture_name,
                hidden_layers,
                seed,
            )

            results.append(result)

            print(
                f"Validation RMSE: "
                f"{result['best_validation_rmse']:.6f} | "
                f"Best epoch: {result['best_epoch']}"
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORTS_DIR / "architecture_individual_results.csv",
        index=False,
    )

    summary_df = (
        results_df.groupby("architecture")
        ["best_validation_rmse"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )

    summary_df.to_csv(
        REPORTS_DIR / "architecture_summary.csv",
        index=False,
    )

    print("\nINDIVIDUAL RESULTS")
    print("------------------")
    print(results_df.to_string(index=False))

    print("\nARCHITECTURE SUMMARY")
    print("--------------------")
    print(summary_df.to_string(index=False))

    plt.figure(figsize=(10, 6))

    plt.boxplot(
        [
            results_df.loc[
                results_df["architecture"] == name,
                "best_validation_rmse",
            ].values
            for name in ARCHITECTURES
        ],
        tick_labels=list(ARCHITECTURES.keys()),
    )

    plt.title("Neural Network Architecture Comparison")
    plt.ylabel("Best Validation RMSE")
    plt.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "architecture_comparison.png",
        dpi=300,
    )

    plt.close()

    print("\nArchitecture experiments completed.")
    print(f"Reports saved in: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
