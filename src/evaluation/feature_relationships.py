
from pathlib import Path

import matplotlib.pyplot as plt

from src.data.preprocessing import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"


def analyze_relationships():

    df = load_dataset()

    features = [
        "dist",
        "dist_min",
        "dist_max",
        "h",
        "year",
        "month",
        "day",
    ]

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(16, 9),
    )

    axes = axes.flatten()

    for index, feature in enumerate(features):

        axes[index].scatter(
            df[feature],
            df["v_rel"],
            alpha=0.4,
        )

        axes[index].set_title(
            f"{feature} vs. v_rel"
        )

        axes[index].set_xlabel(feature)
        axes[index].set_ylabel("Relative Velocity")
        axes[index].grid(True, alpha=0.3)

    axes[-1].axis("off")

    fig.suptitle(
        "CosmicWatch - Feature Relationships",
        fontsize=15,
    )

    fig.tight_layout()

    output_path = REPORTS_DIR / "feature_relationships.png"

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()

    print("Feature relationship plots saved:", output_path)


if __name__ == "__main__":
    analyze_relationships()
