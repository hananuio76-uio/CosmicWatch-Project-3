
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

from src.data.preprocessing import load_dataset, prepare_data


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"


def analyze_mutual_information():

    df = load_dataset()
    data = prepare_data()

    X_train = pd.DataFrame(
        data["X_train"],
        columns=data["feature_columns"],
    )

    y_train = data["y_train"]

    mi_scores = mutual_info_regression(
        X_train,
        y_train,
        random_state=42,
    )

    results = pd.DataFrame({
        "Feature": data["feature_columns"],
        "Mutual Information": mi_scores,
    })

    results = results.sort_values(
        "Mutual Information",
        ascending=False,
    )

    print("MUTUAL INFORMATION ANALYSIS")
    print("=" * 45)
    print(results.to_string(index=False))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = REPORTS_DIR / "mutual_information.csv"

    results.to_csv(
        csv_path,
        index=False,
    )

    plt.figure(figsize=(10, 5))

    plt.bar(
        results["Feature"],
        results["Mutual Information"],
    )

    plt.title("Feature Importance - Mutual Information")
    plt.xlabel("Features")
    plt.ylabel("Mutual Information Score")
    plt.xticks(rotation=30)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    image_path = REPORTS_DIR / "mutual_information.png"

    plt.savefig(
        image_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()

    print("\nCSV saved:", csv_path)
    print("Chart saved:", image_path)


if __name__ == "__main__":
    analyze_mutual_information()
