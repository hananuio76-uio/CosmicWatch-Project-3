
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from src.data.preprocessing import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"

FEATURES = [
    "h",
    "dist",
    "dist_min",
    "dist_max",
    "year",
    "month",
    "day",
]

TARGET = "v_rel"


def assign_velocity_groups(df):
    df = df.copy()

    df["velocity_group"] = pd.cut(
        df[TARGET],
        bins=[0, 10, 20, float("inf")],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    )

    return df


def plot_feature_relationships(df):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    relationships = [
        ("h", TARGET),
        ("dist_min", TARGET),
        ("dist_min", "h"),
        ("dist_max", TARGET),
    ]

    for ax, (x_feature, y_feature) in zip(
        axes.flatten(),
        relationships,
    ):
        scatter = ax.scatter(
            df[x_feature],
            df[y_feature],
            c=df[TARGET],
            cmap="viridis",
            alpha=0.55,
        )

        ax.set_xlabel(x_feature)
        ax.set_ylabel(y_feature)
        ax.set_title(f"{x_feature} vs {y_feature}")
        ax.grid(alpha=0.25)

        fig.colorbar(
            scatter,
            ax=ax,
            label="Relative Velocity",
        )

    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "feature_relationship_interactions.png",
        dpi=300,
    )

    plt.close()


def analyze_group_correlations(df):
    results = []

    for group_name, group in df.groupby(
        "velocity_group",
        observed=False,
    ):
        correlations = group[FEATURES + [TARGET]].corr()

        for feature in FEATURES:
            results.append({
                "velocity_group": group_name,
                "feature": feature,
                "correlation_with_v_rel": correlations.loc[
                    feature,
                    TARGET,
                ],
                "sample_count": len(group),
            })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORTS_DIR / "velocity_group_correlations.csv",
        index=False,
    )

    return results_df


def analyze_feature_interactions(df):
    interactions = [
        ("h", "dist_min"),
        ("h", "dist"),
        ("dist_min", "dist_max"),
        ("dist", "dist_max"),
    ]

    results = []

    for feature_a, feature_b in interactions:
        correlation = df[
            [feature_a, feature_b]
        ].corr().iloc[0, 1]

        results.append({
            "feature_a": feature_a,
            "feature_b": feature_b,
            "pearson_correlation": correlation,
        })

    interaction_df = pd.DataFrame(results)

    interaction_df.to_csv(
        REPORTS_DIR / "feature_pair_correlations.csv",
        index=False,
    )

    return interaction_df


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")

    df = load_dataset()
    df = assign_velocity_groups(df)

    print(f"Dataset shape: {df.shape}")

    print("\nFEATURE CORRELATIONS WITH RELATIVE VELOCITY")
    print("-------------------------------------------")

    correlation = (
        df[FEATURES + [TARGET]]
        .corr(numeric_only=True)[TARGET]
        .drop(TARGET)
        .sort_values(key=abs, ascending=False)
    )

    print(correlation.round(4).to_string())

    correlation.to_csv(
        REPORTS_DIR / "overall_feature_correlations.csv",
        header=["correlation_with_v_rel"],
    )

    print("\nFEATURE PAIR CORRELATIONS")
    print("-------------------------")

    interaction_df = analyze_feature_interactions(df)

    print(
        interaction_df.round(4).to_string(index=False)
    )

    print("\nCORRELATIONS WITHIN VELOCITY GROUPS")
    print("-----------------------------------")

    group_correlations = analyze_group_correlations(df)

    print(
        group_correlations.round(4).to_string(index=False)
    )

    print("\nGenerating relationship plots...")

    plot_feature_relationships(df)

    print("\nFeature interaction analysis completed.")
    print(f"Reports saved in: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
