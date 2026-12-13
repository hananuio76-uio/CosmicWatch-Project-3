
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
from src.models.neural_network import AsteroidRegressor
from src.tracking.mlflow_utils import setup_mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"

SEEDS = [42, 123, 2024, 7, 99]

EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001

TARGET_COLUMN = "v_rel"

FEATURE_SETS = {
    "A_all_features": [
        "dist",
        "dist_min",
        "dist_max",
        "h",
        "year",
        "month",
        "day",
    ],
    "C_single_distance": [
        "dist_min",
        "h",
        "year",
        "month",
        "day",
    ],
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def prepare_data(features, seed):
    df = load_dataset()

    X = df[features]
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


def run_experiment(experiment_name, features, seed):
    set_seed(seed)

    data = prepare_data(features, seed)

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

    model = AsteroidRegressor(
        input_features=len(features),
        hidden_1=64,
        hidden_2=32,
        dropout_rate=0.0,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    loss_function = nn.MSELoss()

    best_val_loss = float("inf")
    best_epoch = 0
    best_model_state = None

    run_name = f"distance-{experiment_name}-seed-{seed}"

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "experiment": experiment_name,
            "features": ",".join(features),
            "feature_count": len(features),
            "hidden_1": 64,
            "hidden_2": 32,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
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

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                best_model_state = copy.deepcopy(
                    model.state_dict()
                )

            mlflow.log_metric(
                "validation_loss",
                val_loss,
                step=epoch + 1,
            )

        best_val_rmse = np.sqrt(best_val_loss)

        mlflow.log_metrics({
            "best_validation_loss": best_val_loss,
            "best_validation_rmse": best_val_rmse,
            "best_epoch": best_epoch,
        })

    return {
        "experiment": experiment_name,
        "seed": seed,
        "feature_count": len(features),
        "best_validation_rmse": best_val_rmse,
        "best_epoch": best_epoch,
    }


def main():
    setup_mlflow()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    print("Starting distance feature robustness experiment...")
    print(f"Seeds: {SEEDS}")

    for experiment_name, features in FEATURE_SETS.items():
        print(f"\nExperiment: {experiment_name}")

        for seed in SEEDS:
            print(f"Running seed {seed}...")

            result = run_experiment(
                experiment_name,
                features,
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
        REPORTS_DIR / "distance_robustness_individual.csv",
        index=False,
    )

    summary_df = (
        results_df.groupby("experiment")
        ["best_validation_rmse"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )

    summary_df.to_csv(
        REPORTS_DIR / "distance_robustness_summary.csv",
        index=False,
    )

    print("\nINDIVIDUAL RESULTS")
    print("------------------")
    print(results_df.to_string(index=False))

    print("\nROBUSTNESS SUMMARY")
    print("------------------")
    print(summary_df.to_string(index=False))

    plt.figure(figsize=(9, 5))

    plt.boxplot(
        [
            results_df.loc[
                results_df["experiment"] == name,
                "best_validation_rmse",
            ].values
            for name in FEATURE_SETS
        ],
        tick_labels=list(FEATURE_SETS.keys()),
    )

    plt.title("Distance Feature Robustness Comparison")
    plt.ylabel("Best Validation RMSE")
    plt.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "distance_feature_robustness.png",
        dpi=300,
    )

    plt.close()

    print("\nDistance feature robustness experiment completed.")
    print(f"Reports saved in: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
