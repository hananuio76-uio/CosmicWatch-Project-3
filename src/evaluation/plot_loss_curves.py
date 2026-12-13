
from pathlib import Path

import matplotlib.pyplot as plt
from mlflow.tracking import MlflowClient

from src.tracking.mlflow_utils import setup_mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"

BASELINE_RUN_ID = "6b12d69afbae4f8f877c13419a5c513b"
OPTIMIZED_RUN_ID = "33676e6c83e54c54a5c83058462b6e52"


def get_loss_history(client, run_id):

    train_history = client.get_metric_history(
        run_id,
        "train_loss",
    )

    val_history = client.get_metric_history(
        run_id,
        "validation_loss",
    )

    train_history.sort(key=lambda item: item.step)
    val_history.sort(key=lambda item: item.step)

    epochs = [item.step for item in train_history]

    train_losses = [item.value for item in train_history]
    val_losses = [item.value for item in val_history]

    return epochs, train_losses, val_losses


def plot_loss_curves():

    setup_mlflow()
    client = MlflowClient()

    baseline = get_loss_history(client, BASELINE_RUN_ID)
    optimized = get_loss_history(client, OPTIMIZED_RUN_ID)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, 5),
    )

    models = [
        ("Baseline PyTorch MLP", baseline),
        ("Optimized PyTorch MLP", optimized),
    ]

    for axis, (title, history) in zip(axes, models):

        epochs, train_losses, val_losses = history

        axis.plot(
            epochs,
            train_losses,
            label="Training Loss",
        )

        axis.plot(
            epochs,
            val_losses,
            label="Validation Loss",
        )

        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_ylabel("MSE Loss")
        axis.legend()
        axis.grid(True, alpha=0.3)

    fig.suptitle(
        "CosmicWatch - Training and Validation Loss",
        fontsize=14,
    )

    fig.tight_layout()

    output_path = REPORTS_DIR / "loss_curves.png"

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    print("LOSS CURVES GENERATED")
    print("=" * 35)
    print("Saved:", output_path)

    plt.show()


if __name__ == "__main__":
    plot_loss_curves()
