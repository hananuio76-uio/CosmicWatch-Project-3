
from pathlib import Path
import mlflow
from mlflow.tracking import MlflowClient

from src.tracking.mlflow_utils import setup_mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = PROJECT_ROOT / "reports" / "model_comparison_report.md"

BASELINE_RUN_ID = "6b12d69afbae4f8f877c13419a5c513b"
OPTIMIZED_RUN_ID = "33676e6c83e54c54a5c83058462b6e52"

METRICS = [
    "test_mae",
    "test_mse",
    "test_rmse",
    "test_r2",
]


def get_run_results(client, run_id):
    run = client.get_run(run_id)

    return {
        "run_name": run.data.tags.get("mlflow.runName", "Unknown"),
        "metrics": run.data.metrics,
        "params": run.data.params,
    }


def compare_models():

    setup_mlflow()
    client = MlflowClient()

    baseline = get_run_results(client, BASELINE_RUN_ID)
    optimized = get_run_results(client, OPTIMIZED_RUN_ID)

    lines = [
        "# CosmicWatch - Model Comparison Report",
        "",
        "## 1. Experiment Overview",
        "",
        "This report compares the baseline and Optuna-optimized",
        "PyTorch regression models using the same test dataset.",
        "",
        "## 2. Model Performance",
        "",
        "| Metric | Baseline | Optimized | Better Model |",
        "|---|---:|---:|---|",
    ]

    for metric in METRICS:

        baseline_value = baseline["metrics"][metric]
        optimized_value = optimized["metrics"][metric]

        if metric == "test_r2":
            winner = "Baseline" if baseline_value > optimized_value else "Optimized"
        else:
            winner = "Baseline" if baseline_value < optimized_value else "Optimized"

        lines.append(
            f"| {metric.upper()} | {baseline_value:.6f} "
            f"| {optimized_value:.6f} | {winner} |"
        )

    lines.extend([
        "",
        "## 3. Relative Performance Change",
        "",
    ])

    for metric in METRICS:

        baseline_value = baseline["metrics"][metric]
        optimized_value = optimized["metrics"][metric]

        if metric == "test_r2":
            change = optimized_value - baseline_value
            interpretation = "increase" if change > 0 else "decrease"
        else:
            change = (
                (optimized_value - baseline_value)
                / baseline_value
            ) * 100

            interpretation = "increase" if change > 0 else "decrease"

        if metric == "test_r2":
            lines.append(
                f"- **{metric.upper()}:** {abs(change):.6f} "
                f"{interpretation} in R²."
            )
        else:
            lines.append(
                f"- **{metric.upper()}:** {abs(change):.2f}% "
                f"{interpretation}."
            )

    lines.extend([
        "",
        "## 4. Hyperparameter Configuration",
        "",
        "### Baseline Model",
        "",
        f"- Hidden layers: 64 → 32",
        f"- Learning rate: 0.001",
        f"- Batch size: 32",
        "",
        "### Optimized Model",
        "",
    ])

    for name, value in optimized["params"].items():
        lines.append(f"- {name}: {value}")

    lines.extend([
        "",
        "## 5. Experimental Conclusion",
        "",
        "The baseline model achieved better performance on all four",
        "test metrics in this experiment.",
        "",
        "Although Optuna improved the validation objective, the",
        "optimized model did not achieve better generalization on",
        "the held-out test dataset.",
        "",
        "The baseline model is therefore the current best model",
        "based on test-set performance.",
        "",
        "## 6. MLflow Run References",
        "",
        f"- Baseline Run ID: `{BASELINE_RUN_ID}`",
        f"- Optimized Run ID: `{OPTIMIZED_RUN_ID}`",
        "",
        "Generated directly from MLflow experiment data.",
    ])

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as file:
        file.write("\n".join(lines))

    print("MODEL COMPARISON COMPLETED")
    print("=" * 35)
    print("Baseline:", baseline["run_name"])
    print("Optimized:", optimized["run_name"])
    print("Report saved:", REPORT_PATH)


if __name__ == "__main__":
    compare_models()
