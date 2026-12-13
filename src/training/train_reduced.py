
import copy
from pathlib import Path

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


RANDOM_STATE = 42
EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001

FEATURE_COLUMNS = [
    "h",
    "dist_min",
    "day",
    "month",
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def set_seed():

    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)


def prepare_data():

    df = load_dataset()

    X = df[FEATURE_COLUMNS]
    y = df["v_rel"]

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

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train.to_numpy(),
        "y_val": y_val.to_numpy(),
        "y_test": y_test.to_numpy(),
        "scaler": scaler,
    }


def create_loader(X, y, shuffle):

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32,
    )

    y_tensor = torch.tensor(
        y,
        dtype=torch.float32,
    ).view(-1, 1)

    dataset = TensorDataset(
        X_tensor,
        y_tensor,
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
    )


def train_reduced_model():

    set_seed()
    setup_mlflow()

    data = prepare_data()

    train_loader = create_loader(
        data["X_train"],
        data["y_train"],
        True,
    )

    val_loader = create_loader(
        data["X_val"],
        data["y_val"],
        False,
    )

    model = AsteroidRegressor(
        input_features=len(FEATURE_COLUMNS),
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

    best_weights = copy.deepcopy(
        model.state_dict()
    )

    with mlflow.start_run(
        run_name="reduced-feature-pytorch-mlp"
    ):

        mlflow.log_params({
            "model_type": "Reduced Feature PyTorch MLP",
            "features": ", ".join(FEATURE_COLUMNS),
            "number_of_features": len(FEATURE_COLUMNS),
            "hidden_1": 64,
            "hidden_2": 32,
            "dropout_rate": 0.0,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "optimizer": "Adam",
            "loss_function": "MSELoss",
            "random_state": RANDOM_STATE,
        })

        for epoch in range(EPOCHS):

            model.train()
            train_loss = 0.0

            for X_batch, y_batch in train_loader:

                optimizer.zero_grad()

                predictions = model(X_batch)
                loss = criterion(
                    predictions,
                    y_batch,
                )

                loss.backward()
                optimizer.step()

                train_loss += loss.item() * len(X_batch)

            train_loss /= len(train_loader.dataset)

            model.eval()
            val_loss = 0.0

            with torch.no_grad():

                for X_batch, y_batch in val_loader:

                    predictions = model(X_batch)

                    loss = criterion(
                        predictions,
                        y_batch,
                    )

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
                "feature_columns": FEATURE_COLUMNS,
                "scaler_mean": data["scaler"].mean_.tolist(),
                "scaler_scale": data["scaler"].scale_.tolist(),
            },
            "preprocessing/scaler_metadata.json",
        )

        print("\nREDUCED MODEL TRAINING COMPLETED")
        print("Best validation loss:", best_val_loss)
        print("Best validation RMSE:", best_val_rmse)
        print("Best epoch:", best_epoch)
        print("Model logged to MLflow.")

    return model, data


if __name__ == "__main__":
    train_reduced_model()
