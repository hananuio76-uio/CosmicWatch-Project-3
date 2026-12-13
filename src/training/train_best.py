
import copy
import json

import mlflow
import mlflow.pytorch
import numpy as np
import optuna
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from src.data.preprocessing import prepare_data
from src.models.neural_network import AsteroidRegressor
from src.tracking.mlflow_utils import setup_mlflow


RANDOM_STATE = 42
EPOCHS = 100


def set_seed():
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)


def create_loader(X, y, batch_size, shuffle):
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    dataset = TensorDataset(X_tensor, y_tensor)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
    )


def train_best_model():

    set_seed()
    setup_mlflow()

    study = optuna.load_study(
        study_name="CosmicWatch-PyTorch-Optimization",
        storage="sqlite:///optuna.db",
    )

    best_params = study.best_params

    data = prepare_data()

    train_loader = create_loader(
        data["X_train"],
        data["y_train"],
        best_params["batch_size"],
        True,
    )

    val_loader = create_loader(
        data["X_val"],
        data["y_val"],
        best_params["batch_size"],
        False,
    )

    model = AsteroidRegressor(
        input_features=7,
        hidden_1=best_params["hidden_1"],
        hidden_2=best_params["hidden_2"],
        dropout_rate=best_params["dropout_rate"],
    )

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=best_params["learning_rate"],
        weight_decay=best_params["weight_decay"],
    )

    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    best_epoch = 0

    with mlflow.start_run(run_name="optimized-pytorch-mlp"):

        mlflow.log_params(best_params)

        mlflow.log_param("epochs", EPOCHS)
        mlflow.log_param("optimizer", "Adam")
        mlflow.log_param("loss_function", "MSELoss")
        mlflow.log_param("random_state", RANDOM_STATE)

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

            if (epoch + 1) % 10 == 0:
                print(
                    f"Epoch [{epoch + 1}/{EPOCHS}] "
                    f"Train Loss: {train_loss:.4f} "
                    f"Validation Loss: {val_loss:.4f}"
                )

        model.load_state_dict(best_weights)

        mlflow.log_metric(
            "best_validation_loss",
            best_val_loss,
        )

        mlflow.log_metric(
            "best_epoch",
            best_epoch,
        )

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

        scaler_metadata = {
            "feature_columns": data["feature_columns"],
            "scaler_mean": data["scaler"].mean_.tolist(),
            "scaler_scale": data["scaler"].scale_.tolist(),
        }

        mlflow.log_dict(
            scaler_metadata,
            "preprocessing/scaler_metadata.json",
        )

        print("\nOPTIMIZED TRAINING COMPLETED")
        print("Best validation loss:", best_val_loss)
        print("Best epoch:", best_epoch)
        print("Model logged to MLflow.")

    return model, data


if __name__ == "__main__":
    train_best_model()
