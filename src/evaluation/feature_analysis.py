
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data.preprocessing import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"


def analyze_features():

    df = load_dataset()

    correlation = df.corr(method="pearson")

    target_correlation = (
        correlation["v_rel"]
        .drop("v_rel")
        .sort_values(ascending=False)
    )

    print("FEATURE CORRELATION WITH RELATIVE VELOCITY")
    print("=" * 55)

    print(target_correlation.to_string())

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    correlation_path = REPORTS_DIR / "feature_correlation.csv"

    target_correlation.to_csv(
        correlation_path,
        header=["correlation_with_v_rel"],
    )

    plt.figure(figsize=(10, 7))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        center=0,
        fmt=".2f",
        linewidths=0.5,
    )

    plt.title("CosmicWatch - Feature Correlation Heatmap")
    plt.tight_layout()

    image_path = REPORTS_DIR / "feature_correlation_heatmap.png"

    plt.savefig(
        image_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()

    print("\nCorrelation CSV saved:", correlation_path)
    print("Heatmap saved:", image_path)


if __name__ == "__main__":
    analyze_features()
