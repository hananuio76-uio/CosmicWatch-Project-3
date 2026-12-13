
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.preprocessing import load_dataset


RANDOM_STATE = 42
TARGET_COLUMN = "v_rel"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"


def split_dataset(df):

    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_STATE,
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
    )

    return {
        "Training": train_df,
        "Validation": val_df,
        "Testing": test_df,
    }


def analyze_distribution():

    df = load_dataset()
    splits = split_dataset(df)

    print("TARGET DISTRIBUTION ANALYSIS")
    print("=" * 55)

    summary = []

    for split_name, split_df in splits.items():

        target = split_df[TARGET_COLUMN]

        print(f"\n{split_name.upper()}")
        print("-" * 40)
        print("Records:", len(target))
        print(f"Mean: {target.mean():.4f}")
        print(f"Median: {target.median():.4f}")
        print(f"Minimum: {target.min():.4f}")
        print(f"Maximum: {target.max():.4f}")
        print(f"Standard deviation: {target.std():.4f}")

        summary.append({
            "Dataset": split_name,
            "Records": len(target),
            "Mean": target.mean(),
            "Median": target.median(),
            "Minimum": target.min(),
            "Maximum": target.max(),
            "Standard Deviation": target.std(),
            "Above 20": (target > 20).sum(),
            "Above 25": (target > 25).sum(),
            "Above 30": (target > 30).sum(),
        })

    summary_df = pd.DataFrame(summary)

    print("\nHIGH-VELOCITY RECORD COUNTS")
    print("=" * 55)
    print(summary_df.to_string(index=False))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORTS_DIR / "target_distribution.csv"

    summary_df.to_csv(
        output_path,
        index=False,
    )

    print("\nReport saved:", output_path)


if __name__ == "__main__":
    analyze_distribution()
