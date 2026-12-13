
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
from src.tracking.mlflow_utils import setup_mlflow, EXPERIMENT_NAME


RANDOM_STATE = 42
EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001

FEATURE_SETS = {
    "A_all_features": [
        "dist", "dist_min", "dist_max",
        "h", "year", "month", "day",
    ],
    "B_distance_and_h": [
        "h", "dist", "dist_min", "dist_max",
    ],
    "C_h_and_dist_min": [
        "h", "dist_min",
    ],
    "D_h_distance_and_date": [
        "h", "dist_min", "day", "month",
    ],
    "E_h_only": [
        "h",
    ],
}


def set_seed():

    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)


def prepare_feature_data(df, features):

    X = df[features]
    y = df["v_rel"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
    )

    X_val, _, y_val, _ = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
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


def run_experiment(df, experiment_name, features):

    set_seed()

    X_train, X_val, y_train, y_val = prepare_feature_data(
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

    with mlflow.start_run(run_name=f"ablation-{experiment_name}"):

        mlflow.log_params({
            "experiment": experiment_name,
            "features": ", ".join(features),
            "number_of_features": len(features),
            "hidden_1": 64,
            "hidden_2": 32,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "dropout_rate": 0.0,
            "epochs": EPOCHS,
            "random_state": RANDOM_STATE,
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

        best_val_rmse = float(np.sqrt(best_val_loss))

        mlflow.log_metric(
            "best_validation_loss",
            best_val_loss,
        )

        mlflow.log_metric(
            "best_validation_rmse",
            best_val_rmse,
        )

        mlflow.log_metric(
            "best_epoch",
            best_epoch,
        )

        print(
            f"{experiment_name}: "
            f"Validation RMSE = {best_val_rmse:.6f}, "
            f"Best epoch = {best_epoch}"
        )

    return {
        "experiment": experiment_name,
        "features": ", ".join(features),
        "number_of_features": len(features),
        "best_validation_loss": best_val_loss,
        "best_validation_rmse": best_val_rmse,
        "best_epoch": best_epoch,
    }


def run_ablation_study():

    setup_mlflow()

    df = load_dataset()

    results = []

    print("FEATURE ABLATION STUDY")
    print("=" * 55)

    for experiment_name, features in FEATURE_SETS.items():

        print(f"\nRunning experiment: {experiment_name}")

        result = run_experiment(
            df,
            experiment_name,
            features,
        )

        results.append(result)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "best_validation_rmse",
    )

    output_path = (
        Path(__file__).resolve().parents[2]
        / "reports"
        / "feature_ablation_results.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        output_path,
        index=False,
    )

    print("\nFEATURE ABLATION RESULTS")
    print("=" * 70)
    print(results_df.to_string(index=False))

    print("\nBest feature configuration:")
    print(results_df.iloc[0]["experiment"])

    print("\nResults saved:", output_path)


if __name__ == "__main__":
    run_ablation_study()
