
import copy

import numpy as np
import torch
import torch.nn as nn
import mlflow
import mlflow.pytorch
import joblib

from torch.utils.data import DataLoader, TensorDataset

from src.data.preprocessing import prepare_data
from src.models.neural_network import AsteroidRegressor
from src.tracking.mlflow_utils import setup_mlflow


RANDOM_STATE = 42
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.001


def set_seed(seed=RANDOM_STATE):
    np.random.seed(seed)
    torch.manual_seed(seed)


def create_loader(X, y, batch_size, shuffle):
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    dataset = TensorDataset(X_tensor, y_tensor)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
    )


def train_model(epochs=EPOCHS):

    set_seed()

    device = torch.device("cpu")

    data = prepare_data()

    train_loader = create_loader(
        data["X_train"],
        data["y_train"],
        BATCH_SIZE,
        True,
    )

    val_loader = create_loader(
        data["X_val"],
        data["y_val"],
        BATCH_SIZE,
        False,
    )

    model = AsteroidRegressor().to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    best_epoch = 0

    history = {
        "train_loss": [],
        "val_loss": [],
    }

    with mlflow.start_run(run_name="baseline-pytorch-mlp"):

        mlflow.log_params({
            "model": "AsteroidRegressor",
            "input_features": 7,
            "hidden_1": 64,
            "hidden_2": 32,
            "dropout_rate": 0.0,
            "batch_size": BATCH_SIZE,
            "epochs": epochs,
            "learning_rate": LEARNING_RATE,
            "optimizer": "Adam",
            "loss_function": "MSELoss",
            "random_state": RANDOM_STATE,
        })

        for epoch in range(epochs):

            model.train()
            train_loss = 0.0

            for X_batch, y_batch in train_loader:

                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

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

                    X_batch = X_batch.to(device)
                    y_batch = y_batch.to(device)

                    predictions = model(X_batch)
                    loss = criterion(predictions, y_batch)

                    val_loss += loss.item() * len(X_batch)

            val_loss /= len(val_loader.dataset)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            mlflow.log_metrics({
                "train_loss": train_loss,
                "validation_loss": val_loss,
            }, step=epoch + 1)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                best_weights = copy.deepcopy(model.state_dict())

            if (epoch + 1) % 10 == 0:
                print(
                    f"Epoch [{epoch + 1}/{epochs}] "
                    f"Train Loss: {train_loss:.4f} "
                    f"Validation Loss: {val_loss:.4f}"
                )

        model.load_state_dict(best_weights)

        mlflow.log_metric("best_validation_loss", best_val_loss)
        mlflow.log_metric("best_epoch", best_epoch)

        
        input_example = torch.tensor(
            data["X_train"][:1],
            dtype=torch.float32,
        )

        mlflow.pytorch.log_model(
            model,
            name="asteroid_regressor",
            input_example=input_example,
            serialization_format="pickle",
        )

        mlflow.log_dict(
        {
        "feature_columns": data["feature_columns"],
        "scaler_mean": data["scaler"].mean_.tolist(),
        "scaler_scale": data["scaler"].scale_.tolist(),
        },
    "preprocessing/scaler_metadata.json",
)


        print("\nTraining completed.")
        print(f"Best validation loss: {best_val_loss:.4f}")
        print(f"Best epoch: {best_epoch}")
        print("Model logged to MLflow.")

    return model, history, data


if __name__ == "__main__":
    setup_mlflow()
    train_model()
