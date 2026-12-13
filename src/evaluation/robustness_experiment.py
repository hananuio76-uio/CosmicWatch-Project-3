
from pathlib import Path
import copy

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.data.preprocessing import load_dataset
from src.models.neural_network import AsteroidRegressor
from src.tracking.mlflow_utils import setup_mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"

EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001

RANDOM_SEEDS = [42, 123, 2024, 7, 99]

FEATURE_SETS = {
    "A_all_features": [
        "dist", "dist_min", "dist_max",
        "h", "year", "month", "day",
    ],
    "D_reduced_features": [
        "h", "dist_min", "day", "month",
    ],
}


def set_seed(seed):

    np.random.seed(seed)
    torch.manual_seed(seed)


def prepare_data(df, features):

    X = df[features]
    y = df["v_rel"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
    )

    X_val, _, y_val, _ = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    return X_train, X_val, y_train.to_numpy(), y_val.to_numpy()


def create_loader(X, y, shuffle):

    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    dataset = TensorDataset(X_tensor, y_tensor)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
    )


def train_experiment(df, configuration, features, seed):

    set_seed(seed)

    X_train, X_val, y_train, y_val = prepare_data(
        df,
        features,
    )

    train_loader = create_loader(
        X_train,
        y_train,
        True,
    )

    val_loader = create_loader(
        X_val,
        y_val,
        False,
    )

    model = AsteroidRegressor(
        input_features=len(features),
        hidden_1=64,
        hidden_2=32,
        dropout_rate=0.0,
    )

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_weights = copy.deepcopy(model.state_dict())

    run_name = f"robustness-{configuration}-seed-{seed}"

    with mlflow.start_run(run_name=run_name):

        mlflow.log_params({
            "configuration": configuration,
            "features": ", ".join(features),
            "number_of_features": len(features),
            "random_seed": seed,
            "hidden_1": 64,
            "hidden_2": 32,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "epochs": EPOCHS,
            "optimizer": "Adam",
            "loss_function": "MSELoss",
        })

        for epoch in range(EPOCHS):

            model.train()
            train_loss = 0.0

            for X_batch, y_batch in train_loader:

                optimizer.zero_grad()

                predictions = model(X_batch)
                loss = criterion(predictions, y_batch)

                loss.backward()
                optimizer.step()

                train_loss += loss.item() * len(X_batch)

            train_loss /= len(train_loader.dataset)

            model.eval()
            val_loss = 0.0

            with torch.no_grad():

                for X_batch, y_batch in val_loader:

                    predictions = model(X_batch)
                    loss = criterion(predictions, y_batch)

                    val_loss += loss.item() * len(X_batch)

            val_loss /= len(val_loader.dataset)

            mlflow.log_metrics({
                "train_loss": train_loss,
                "validation_loss": val_loss,
            }, step=epoch + 1)

            if val_loss < best_val_loss:

                best_val_loss = val_loss
                best_epoch = epoch + 1

                best_weights = copy.deepcopy(
                    model.state_dict()
                )

        model.load_state_dict(best_weights)

        best_rmse = float(np.sqrt(best_val_loss))

        mlflow.log_metric("best_validation_rmse", best_rmse)
        mlflow.log_metric("best_validation_loss", best_val_loss)
        mlflow.log_metric("best_epoch", best_epoch)

    return {
        "configuration": configuration,
        "seed": seed,
        "validation_rmse": best_rmse,
        "best_epoch": best_epoch,
    }


def run_robustness_experiment():

    setup_mlflow()

    df = load_dataset()

    results = []

    print("MULTI-SEED ROBUSTNESS EXPERIMENT")
    print("=" * 55)

    for configuration, features in FEATURE_SETS.items():

        print(f"\nConfiguration: {configuration}")

        for seed in RANDOM_SEEDS:

            result = train_experiment(
                df,
                configuration,
                features,
                seed,
            )

            results.append(result)

            print(
                f"Seed {seed}: "
                f"Validation RMSE = {result['validation_rmse']:.6f}, "
                f"Best epoch = {result['best_epoch']}"
            )

    results_df = pd.DataFrame(results)

    summary_df = (
        results_df.groupby("configuration")["validation_rmse"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )

    summary_df = summary_df.sort_values("mean")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        REPORTS_DIR / "robustness_individual_results.csv",
        index=False,
    )

    summary_df.to_csv(
        REPORTS_DIR / "robustness_summary.csv",
        index=False,
    )

    print("\nROBUSTNESS SUMMARY")
    print("=" * 65)
    print(summary_df.to_string(index=False))

    print("\nIndividual results saved:")
    print(REPORTS_DIR / "robustness_individual_results.csv")

    print("\nSummary saved:")
    print(REPORTS_DIR / "robustness_summary.csv")


if __name__ == "__main__":
    run_robustness_experiment()
