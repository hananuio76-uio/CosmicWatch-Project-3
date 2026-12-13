
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.data.preprocessing import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"

FEATURE_COLUMNS = [
    "h",
    "dist",
    "dist_min",
    "dist_max",
]

TARGET_COLUMN = "v_rel"


def assign_velocity_group(df):
    df = df.copy()

    df["velocity_group"] = pd.cut(
        df[TARGET_COLUMN],
        bins=[0, 10, 20, float("inf")],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
        right=True,
    )

    return df


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading asteroid dataset...")

    df = load_dataset()
    df = assign_velocity_group(df)

    print(f"\nDataset shape: {df.shape}")

    print("\nVELOCITY GROUP COUNTS")
    print("---------------------")

    group_counts = (
        df["velocity_group"]
        .value_counts(sort=False)
        .rename("count")
        .to_frame()
    )

    group_counts["percentage"] = (
        group_counts["count"] / len(df) * 100
    )

    print(group_counts.round(2).to_string())

    print("\nVELOCITY GROUP FEATURE STATISTICS")
    print("---------------------------------")

    grouped = df.groupby(
        "velocity_group",
        observed=False,
    )

    summary = grouped[
        [TARGET_COLUMN] + FEATURE_COLUMNS
    ].agg(["count", "mean", "median", "std"])

    print(summary.round(4).to_string())

    summary.to_csv(
        REPORTS_DIR / "velocity_group_statistics.csv"
    )

    print("\nGenerating velocity group plots...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes = axes.flatten()

    for ax, feature in zip(
        axes,
        [TARGET_COLUMN] + FEATURE_COLUMNS[:3],
    ):
        df.boxplot(
            column=feature,
            by="velocity_group",
            ax=ax,
            grid=False,
        )

        ax.set_title(f"{feature} by Velocity Group")
        ax.set_xlabel("Velocity Group")
        ax.set_ylabel(feature)

    plt.suptitle("Asteroid Feature Distribution by Velocity Group")
    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "velocity_group_feature_comparison.png",
        dpi=300,
    )

    plt.close()

    print("\nGenerating group count chart...")

    counts = df["velocity_group"].value_counts(
        sort=False
    )

    plt.figure(figsize=(8, 5))

    counts.plot(
        kind="bar",
        rot=0,
    )

    plt.title("Asteroid Count by Velocity Group")
    plt.xlabel("Velocity Group")
    plt.ylabel("Number of Observations")
    plt.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "velocity_group_counts.png",
        dpi=300,
    )

    plt.close()

    print("\nVelocity group analysis completed.")
    print(f"Reports saved in: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
