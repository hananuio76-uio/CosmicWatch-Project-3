
from pathlib import Path
import copy
import random

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data.preprocessing import load_dataset
from src.models.neural_network import AsteroidRegressor
from src.tracking.mlflow_utils import setup_mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RANDOM_STATE = 42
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


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def prepare_data():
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

    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    return {
        "X_train": X_train_scaled,
        "X_val": X_val_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train.to_numpy(),
        "y_val": y_val.to_numpy(),
        "y_test": y_test.to_numpy(),
        "scaler": scaler,
    }


def calculate_sample_weights(y_train):
    weights = np.ones(len(y_train), dtype=np.float32)

    weights[y_train >= 10] = 1.5
    weights[y_train >= 20] = 3.0

    return weights


def main():
    set_seed(RANDOM_STATE)
    setup_mlflow()

    print("Preparing weighted training dataset...")

    data = prepare_data()

    sample_weights = calculate_sample_weights(
        data["y_train"]
    )

    X_train = torch.tensor(
        data["X_train"],
        dtype=torch.float32,
    )

    y_train = torch.tensor(
        data["y_train"],
        dtype=torch.float32,
    ).view(-1, 1)

    weights_tensor = torch.tensor(
        sample_weights,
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
        weights_tensor,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model = AsteroidRegressor(
        input_features=len(FEATURE_COLUMNS),
        hidden_1=64,
        hidden_2=32,
        dropout_rate=0.0,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    loss_function = nn.MSELoss(reduction="none")

    best_val_loss = float("inf")
    best_epoch = 0
    best_model_state = None

    print("\nStarting weighted model training...")

    with mlflow.start_run(
        run_name="weighted-pytorch-mlp"
    ):
        mlflow.log_params({
            "model": "AsteroidRegressor",
            "features": len(FEATURE_COLUMNS),
            "hidden_1": 64,
            "hidden_2": 32,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "loss_function": "weighted_mse",
            "weight_below_10": 1.0,
            "weight_10_to_20": 1.5,
            "weight_20_or_above": 3.0,
            "random_state": RANDOM_STATE,
        })

        for epoch in range(EPOCHS):
            model.train()

            train_loss_total = 0.0

            for X_batch, y_batch, weight_batch in train_loader:
                optimizer.zero_grad()

                predictions = model(X_batch)

                individual_losses = loss_function(
                    predictions,
                    y_batch,
                )

                weighted_loss = (
                    individual_losses * weight_batch
                ).mean()

                weighted_loss.backward()
                optimizer.step()

                train_loss_total += (
                    weighted_loss.item() * len(X_batch)
                )

            train_loss = (
                train_loss_total / len(train_dataset)
            )

            model.eval()

            with torch.no_grad():
                val_predictions = model(X_val)
                val_loss = nn.functional.mse_loss(
                    val_predictions,
                    y_val,
                ).item()

            mlflow.log_metrics({
                "train_loss": train_loss,
                "validation_loss": val_loss,
            }, step=epoch + 1)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                best_model_state = copy.deepcopy(
                    model.state_dict()
                )

            if (epoch + 1) % 10 == 0:
                print(
                    f"Epoch [{epoch + 1}/{EPOCHS}] "
                    f"Weighted Train Loss: {train_loss:.4f} "
                    f"Validation Loss: {val_loss:.4f}"
                )

        model.load_state_dict(best_model_state)
        model.eval()

        best_val_rmse = np.sqrt(best_val_loss)

        mlflow.log_metrics({
            "best_validation_loss": best_val_loss,
            "best_validation_rmse": best_val_rmse,
            "best_epoch": best_epoch,
        })

        input_example = torch.zeros(
            (1, len(FEATURE_COLUMNS)),
            dtype=torch.float32,
        ).numpy()

        mlflow.pytorch.log_model(
            model,
            artifact_path="asteroid_regressor",
            input_example=input_example,
            serialization_format="pickle",
        )

        import json

        scaler_metadata = {
            "feature_columns": FEATURE_COLUMNS,
            "mean": data["scaler"].mean_.tolist(),
            "scale": data["scaler"].scale_.tolist(),
        }

        mlflow.log_text(
            json.dumps(scaler_metadata, indent=4),
            "preprocessing/scaler_metadata.json",
        )

        print("\nWEIGHTED MODEL TRAINING COMPLETED")
        print(f"Best validation loss: {best_val_loss:.6f}")
        print(f"Best validation RMSE: {best_val_rmse:.6f}")
        print(f"Best epoch: {best_epoch}")
        print("Model logged to MLflow.")


if __name__ == "__main__":
    main()
