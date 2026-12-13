
from pathlib import Path
import copy
import json
import random

import joblib
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.data.preprocessing import load_dataset
from src.tracking.mlflow_utils import setup_mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

SEED = 42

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

HIDDEN_LAYERS = [128, 64]
DROPOUT_RATE = 0.10
WEIGHT_DECAY = 0.0

EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001


class FinalAsteroidRegressor(nn.Module):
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


def prepare_data():
    df = load_dataset()

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=SEED,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=SEED,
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


def calculate_metrics(actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    r2 = r2_score(actual, predicted)

    return {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "R2": float(r2),
    }


def save_artifacts(
    model,
    scaler,
    metrics,
    best_epoch,
):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODELS_DIR / "final_model.pth"
    scaler_path = MODELS_DIR / "final_scaler.joblib"
    metadata_path = MODELS_DIR / "final_model_metadata.json"

    torch.save(
        model.state_dict(),
        model_path,
    )

    joblib.dump(
        scaler,
        scaler_path,
    )

    metadata = {
        "model_name": "CosmicWatch Final PyTorch Regressor",
        "architecture": HIDDEN_LAYERS,
        "input_features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "dropout_rate": DROPOUT_RATE,
        "weight_decay": WEIGHT_DECAY,
        "best_epoch": best_epoch,
        "random_state": SEED,
        "prediction_units": "source dataset v_rel units",
        "test_metrics": metrics,
    }

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
        )

    return model_path, scaler_path, metadata_path


def save_report(
    validation_rmse,
    best_epoch,
    test_metrics,
):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORTS_DIR / "final_model_selection_report.md"

    report = f"""# CosmicWatch Final Model Selection

## Selected configuration

- Architecture: 7 → 128 → 64 → 1
- Activation: ReLU
- Dropout: {DROPOUT_RATE}
- Weight decay: {WEIGHT_DECAY}
- Optimizer: Adam
- Learning rate: {LEARNING_RATE}
- Batch size: {BATCH_SIZE}
- Maximum epochs: {EPOCHS}
- Random seed: {SEED}

## Model selection

The selected configuration was chosen because it achieved the
lowest mean validation RMSE in the five-seed regularization
experiment.

Five-seed mean validation RMSE: 4.612154

The improvement over the unregularized wide control
(4.616101) is very small and should not be interpreted as
a decisive performance gain.

## Final training

- Best validation RMSE: {validation_rmse:.6f}
- Best epoch: {best_epoch}

## Test partition evaluation

| Metric | Result |
|---|---:|
| MAE | {test_metrics["MAE"]:.6f} |
| MSE | {test_metrics["MSE"]:.6f} |
| RMSE | {test_metrics["RMSE"]:.6f} |
| R² | {test_metrics["R2"]:.6f} |

## Important limitations

1. The test partition has been inspected repeatedly during
   previous exploratory experiments. It is not an untouched
   final test set.

2. Feature selection and model configuration decisions used
   validation results from repeated experiments.

3. The dataset contains relatively few high-velocity examples.
   Performance on extreme velocities remains a limitation.

4. This evaluation does not establish performance on future
   asteroid observations or an independent external dataset.

5. The selected configuration is a provisional engineering
   choice. Its validation advantage over other regularization
   configurations is very small.

## Saved artifacts

- models/final_model.pth
- models/final_scaler.joblib
- models/final_model_metadata.json
"""

    with open(
        report_path,
        "w",
        encoding="utf-8",
        newline="\n",
    ) as file:
        file.write(report)

    return report_path


def main():
    set_seed(SEED)

    setup_mlflow()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("Starting final model selection...")
    print(f"Architecture: {HIDDEN_LAYERS}")
    print(f"Dropout: {DROPOUT_RATE}")
    print(f"Random seed: {SEED}")

    data = prepare_data()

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

    X_test = torch.tensor(
        data["X_test"],
        dtype=torch.float32,
    )

    train_dataset = TensorDataset(
        X_train,
        y_train,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model = FinalAsteroidRegressor(
        input_features=len(FEATURE_COLUMNS),
        hidden_layers=HIDDEN_LAYERS,
        dropout_rate=DROPOUT_RATE,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    loss_function = nn.MSELoss()

    best_val_loss = float("inf")
    best_epoch = 0
    best_model_state = None

    with mlflow.start_run(
        run_name="cosmicwatch-final-selected-model"
    ) as run:

        mlflow.log_params({
            "model_type": "PyTorch MLP",
            "architecture": str(HIDDEN_LAYERS),
            "input_features": len(FEATURE_COLUMNS),
            "dropout_rate": DROPOUT_RATE,
            "weight_decay": WEIGHT_DECAY,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "optimizer": "Adam",
            "loss_function": "MSE",
            "random_state": SEED,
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

        model.load_state_dict(best_model_state)
        model.eval()

        with torch.no_grad():
            test_predictions = model(X_test).numpy().flatten()

        test_metrics = calculate_metrics(
            data["y_test"],
            test_predictions,
        )

        validation_rmse = np.sqrt(best_val_loss)

        mlflow.log_metrics({
            "best_validation_loss": best_val_loss,
            "best_validation_rmse": validation_rmse,
            "best_epoch": best_epoch,
            "test_mae": test_metrics["MAE"],
            "test_mse": test_metrics["MSE"],
            "test_rmse": test_metrics["RMSE"],
            "test_r2": test_metrics["R2"],
        })

        model_path, scaler_path, metadata_path = save_artifacts(
            model,
            data["scaler"],
            test_metrics,
            best_epoch,
        )

        mlflow.log_artifact(str(scaler_path))
        mlflow.log_artifact(str(metadata_path))
        mlflow.log_artifact(str(model_path))

        mlflow.pytorch.log_model(
            model,
            artifact_path="asteroid_regressor",
            input_example=X_train[:5].numpy(),
            serialization_format="pickle",
        )

        run_id = run.info.run_id

    report_path = save_report(
        validation_rmse,
        best_epoch,
        test_metrics,
    )

    print("\nFINAL MODEL RESULTS")
    print("-------------------")
    print(f"Best validation RMSE: {validation_rmse:.6f}")
    print(f"Best epoch: {best_epoch}")

    print("\nTEST METRICS")
    print("------------")

    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.6f}")

    print("\nSAVED ARTIFACTS")
    print("---------------")
    print(model_path)
    print(scaler_path)
    print(metadata_path)
    print(report_path)

    print(f"\nMLflow run ID: {run_id}")
    print("\nFinal model selection completed.")


if __name__ == "__main__":
    main()
