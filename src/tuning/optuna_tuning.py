
import numpy as np
import optuna
import torch
import torch.nn as nn
import mlflow

from torch.utils.data import DataLoader, TensorDataset

from src.data.preprocessing import prepare_data
from src.models.neural_network import AsteroidRegressor
from src.tracking.mlflow_utils import setup_mlflow, EXPERIMENT_NAME


RANDOM_STATE = 42
N_TRIALS = 20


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


def objective(trial):

    set_seed()

    data = prepare_data()

    hidden_1 = trial.suggest_int("hidden_1", 32, 128, step=32)
    hidden_2 = trial.suggest_int("hidden_2", 16, 64, step=16)

    learning_rate = trial.suggest_float(
        "learning_rate", 0.0001, 0.01, log=True
    )

    batch_size = trial.suggest_categorical(
        "batch_size", [16, 32, 64]
    )

    dropout_rate = trial.suggest_float(
        "dropout_rate", 0.0, 0.4
    )

    weight_decay = trial.suggest_float(
        "weight_decay", 1e-6, 1e-2, log=True
    )

    train_loader = create_loader(
        data["X_train"],
        data["y_train"],
        batch_size,
        True,
    )

    val_loader = create_loader(
        data["X_val"],
        data["y_val"],
        batch_size,
        False,
    )

    model = AsteroidRegressor(
        input_features=7,
        hidden_1=hidden_1,
        hidden_2=hidden_2,
        dropout_rate=dropout_rate,
    )

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    best_val_rmse = float("inf")

    for epoch in range(100):

        model.train()

        for X_batch, y_batch in train_loader:

            optimizer.zero_grad()

            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)

            loss.backward()
            optimizer.step()

        model.eval()

        squared_errors = []

        with torch.no_grad():
            for X_batch, y_batch in val_loader:

                predictions = model(X_batch)

                squared_errors.extend(
                    (predictions - y_batch).numpy().flatten() ** 2
                )

        val_rmse = float(np.sqrt(np.mean(squared_errors)))

        best_val_rmse = min(best_val_rmse, val_rmse)

        trial.report(val_rmse, epoch)

        if trial.should_prune():
            raise optuna.TrialPruned()

    return best_val_rmse


def run_optimization():

    setup_mlflow()

    study = optuna.create_study(
    study_name="CosmicWatch-PyTorch-Optimization",
    storage="sqlite:///optuna.db",
    load_if_exists=True,
    direction="minimize",
    sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    pruner=optuna.pruners.MedianPruner(),
    )

    with mlflow.start_run(run_name="optuna-optimization"):

        mlflow.log_param("optimization_method", "Optuna TPE")
        mlflow.log_param("number_of_trials", N_TRIALS)

        study.optimize(
            objective,
            n_trials=N_TRIALS,
        )

        mlflow.log_metric(
            "best_validation_rmse",
            study.best_value,
        )

        mlflow.log_params({
            f"best_{key}": value
            for key, value in study.best_params.items()
        })

    print("\nOPTUNA OPTIMIZATION COMPLETE")
    print("=" * 40)
    print("Best validation RMSE:", study.best_value)
    print("Best parameters:")

    for key, value in study.best_params.items():
        print(f"{key}: {value}")

    return study


if __name__ == "__main__":
    run_optimization()
