
from pathlib import Path
import random

import mlflow
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from src.data.preprocessing import load_dataset
from src.tracking.mlflow_utils import setup_mlflow

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"

SEEDS = [42, 123, 2024, 7, 99]

EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001

HIDDEN_LAYERS = [128, 64]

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

EXPERIMENTS = {
    "A_control": {
        "dropout": 0.0,
        "weight_decay": 0.0,
    },
    "B_light_dropout": {
        "dropout": 0.1,
        "weight_decay": 0.0,
    },
    "C_moderate_dropout": {
        "dropout": 0.2,
        "weight_decay": 0.0,
    },
    "D_weight_decay": {
        "dropout": 0.0,
        "weight_decay": 0.001,
    },
    "E_combined": {
        "dropout": 0.1,
        "weight_decay": 0.001,
    },
}


class RegularizedRegressor(nn.Module):
    def __init__(
        self,
        input_features,
        hidden_layers,
        dropout_rate,
    ):
        super().__init__()

        layers = []
        previous_size = input_features

        for hidden_size in hidden_layers:
            layers.append(
                nn.Linear(previous_size, hidden_size)
            )
            layers.append(nn.ReLU())

            if dropout_rate > 0:
                layers.append(
                    nn.Dropout(dropout_rate)
                )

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


def run_experiment(
    experiment_name,
    dropout_rate,
    weight_decay,
    seed,
):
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

    model = RegularizedRegressor(
        input_features=len(FEATURE_COLUMNS),
        hidden_layers=HIDDEN_LAYERS,
        dropout_rate=dropout_rate,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=weight_decay,
    )

    loss_function = nn.MSELoss()

    best_val_loss = float("inf")
    best_epoch = 0

    run_name = (
        f"regularization-{experiment_name}-seed-{seed}"
    )

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "experiment": experiment_name,
            "architecture": str(HIDDEN_LAYERS),
            "dropout_rate": dropout_rate,
            "weight_decay": weight_decay,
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

        best_val_rmse = np.sqrt(best_val_loss)

        mlflow.log_metrics({
            "best_validation_loss": best_val_loss,
            "best_validation_rmse": best_val_rmse,
            "best_epoch": best_epoch,
        })

    return {
        "experiment": experiment_name,
        "seed": seed,
        "dropout_rate": dropout_rate,
        "weight_decay": weight_decay,
        "best_validation_rmse": best_val_rmse,
        "best_epoch": best_epoch,
    }


def main():
    setup_mlflow()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    print("Starting regularization experiments...")
    print(f"Seeds: {SEEDS}")
    print(f"Architecture: {HIDDEN_LAYERS}")

    for experiment_name, settings in EXPERIMENTS.items():
        print(f"\nExperiment: {experiment_name}")
        print(f"Settings: {settings}")

        for seed in SEEDS:
            print(f"Running seed {seed}...")

            result = run_experiment(
                experiment_name=experiment_name,
                dropout_rate=settings["dropout"],
                weight_decay=settings["weight_decay"],
                seed=seed,
            )

            results.append(result)

            print(
                f"Validation RMSE: "
                f"{result['best_validation_rmse']:.6f} | "
                f"Best epoch: {result['best_epoch']}"
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORTS_DIR / "regularization_individual_results.csv",
        index=False,
    )

    summary_df = (
        results_df.groupby("experiment")
        ["best_validation_rmse"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )

    summary_df.to_csv(
        REPORTS_DIR / "regularization_summary.csv",
        index=False,
    )

    print("\nINDIVIDUAL RESULTS")
    print("------------------")
    print(results_df.to_string(index=False))

    print("\nREGULARIZATION SUMMARY")
    print("----------------------")
    print(summary_df.to_string(index=False))

    plt.figure(figsize=(11, 6))

    plt.boxplot(
        [
            results_df.loc[
                results_df["experiment"] == name,
                "best_validation_rmse",
            ].values
            for name in EXPERIMENTS
        ],
        tick_labels=list(EXPERIMENTS.keys()),
    )

    plt.title("Regularization Experiment Comparison")
    plt.ylabel("Best Validation RMSE")
    plt.xticks(rotation=15)
    plt.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "regularization_comparison.png",
        dpi=300,
    )

    plt.close()

    print("\nRegularization experiments completed.")
    print(f"Reports saved in: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
