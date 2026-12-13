
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.inference.predict import AsteroidPredictor


class BatchAsteroidPredictor:
    def __init__(self):
        self.predictor = AsteroidPredictor()

    def predict_batch(self, records):
        if not isinstance(records, list):
            raise TypeError("Records must be provided as a list.")

        if not records:
            raise ValueError("At least one asteroid record is required.")

        validated_records = []

        for index, record in enumerate(records):
            try:
                validated = self.predictor._validate_input(record)
                validated_records.append(validated[0])

            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid asteroid record at index {index}: {error}"
                ) from error

        input_array = np.vstack(validated_records)

        input_df = pd.DataFrame(
            input_array,
            columns=self.predictor.feature_columns,
        )

        scaled_input = self.predictor.scaler.transform(input_df)

        input_tensor = torch.tensor(
            scaled_input,
            dtype=torch.float32,
            device=self.predictor.device,
        )

        self.predictor.model.eval()

        with torch.no_grad():
            predictions = (
                self.predictor.model(input_tensor)
                .cpu()
                .numpy()
                .flatten()
            )

        results = pd.DataFrame(records)

        results["predicted_v_rel"] = predictions

        return results


if __name__ == "__main__":
    sample_records = [
        {
            "dist": 0.020,
            "dist_min": 0.019,
            "dist_max": 0.021,
            "h": 25.0,
            "year": 2025,
            "month": 6,
            "day": 15,
        },
        {
            "dist": 0.035,
            "dist_min": 0.033,
            "dist_max": 0.037,
            "h": 22.5,
            "year": 2025,
            "month": 8,
            "day": 20,
        },
        {
            "dist": 0.015,
            "dist_min": 0.014,
            "dist_max": 0.016,
            "h": 28.0,
            "year": 2024,
            "month": 3,
            "day": 10,
        },
    ]

    batch_predictor = BatchAsteroidPredictor()

    results = batch_predictor.predict_batch(sample_records)

    print("COSMICWATCH BATCH PREDICTIONS")
    print("-----------------------------")
    print(results.to_string(index=False))

    print("\nBATCH SUMMARY")
    print("-------------")
    print(f"Total records: {len(results)}")
    print(
        f"Average predicted velocity: "
        f"{results['predicted_v_rel'].mean():.6f}"
    )
    print(
        f"Minimum predicted velocity: "
        f"{results['predicted_v_rel'].min():.6f}"
    )
    print(
        f"Maximum predicted velocity: "
        f"{results['predicted_v_rel'].max():.6f}"
    )
