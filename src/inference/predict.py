
from pathlib import Path
import json

import joblib
import numpy as np
import torch
import torch.nn as nn
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "final_model.pth"
SCALER_PATH = PROJECT_ROOT / "models" / "final_scaler.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "final_model_metadata.json"


class FinalAsteroidRegressor(nn.Module):
    def __init__(
        self,
        input_features,
        hidden_layers,
        dropout_rate,
    ):
        super().__init__()

        layers = []
        previous_size = input_features

        for hidden_size in hidden_layers:
            layers.append(
                nn.Linear(previous_size, hidden_size)
            )
            layers.append(nn.ReLU())

            if dropout_rate > 0:
                layers.append(
                    nn.Dropout(dropout_rate)
                )

            previous_size = hidden_size

        layers.append(
            nn.Linear(previous_size, 1)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class AsteroidPredictor:
    def __init__(self):
        self.device = torch.device("cpu")

        self._validate_artifacts()

        with open(
            METADATA_PATH,
            "r",
            encoding="utf-8",
        ) as file:
            self.metadata = json.load(file)

        self.feature_columns = self.metadata["input_features"]

        self.scaler = joblib.load(SCALER_PATH)

        self.model = FinalAsteroidRegressor(
            input_features=len(self.feature_columns),
            hidden_layers=self.metadata["architecture"],
            dropout_rate=self.metadata["dropout_rate"],
        )

        state_dict = torch.load(
            MODEL_PATH,
            map_location=self.device,
            weights_only=True,
        )

        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    def _validate_artifacts(self):
        required_files = [
            MODEL_PATH,
            SCALER_PATH,
            METADATA_PATH,
        ]

        for file_path in required_files:
            if not file_path.exists():
                raise FileNotFoundError(
                    f"Required artifact not found: {file_path}"
                )

    def _validate_input(self, features):
        if not isinstance(features, dict):
            raise TypeError(
                "Input must be a dictionary."
            )

        missing_features = [
            column
            for column in self.feature_columns
            if column not in features
        ]

        extra_features = [
            column
            for column in features
            if column not in self.feature_columns
        ]

        if missing_features:
            raise ValueError(
                f"Missing features: {missing_features}"
            )

        if extra_features:
            raise ValueError(
                f"Unexpected features: {extra_features}"
            )

        values = []

        for column in self.feature_columns:
            value = features[column]

            if isinstance(value, (bool, np.bool_)):
                raise TypeError(
                    f"{column} must be numeric, not boolean."
                )

            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                raise TypeError(
                    f"{column} must be numeric."
                )

            if not np.isfinite(numeric_value):
                raise ValueError(
                    f"{column} must be finite."
                )

            values.append(numeric_value)

        if not 1 <= values[self.feature_columns.index("month")] <= 12:
            raise ValueError("month must be between 1 and 12.")

        if not 1 <= values[self.feature_columns.index("day")] <= 31:
            raise ValueError("day must be between 1 and 31.")

        return np.array(
            values,
            dtype=np.float64,
        ).reshape(1, -1)

    def predict(self, features):
        input_array = self._validate_input(features)

        input_df = pd.DataFrame(
        input_array,
        columns=self.feature_columns,
        )

        scaled_input = self.scaler.transform(input_df)

        input_tensor = torch.tensor(
            scaled_input,
            dtype=torch.float32,
            device=self.device,
        )

        self.model.eval()

        with torch.no_grad():
            prediction = self.model(
                input_tensor
            ).item()

        return {
            "predicted_v_rel": float(prediction),
            "target": self.metadata["target"],
            "model": self.metadata["model_name"],
        }


def predict_velocity(features):
    predictor = AsteroidPredictor()
    return predictor.predict(features)


if __name__ == "__main__":
    sample_features = {
        "dist": 0.020,
        "dist_min": 0.019,
        "dist_max": 0.021,
        "h": 25.0,
        "year": 2025,
        "month": 6,
        "day": 15,
    }

    predictor = AsteroidPredictor()

    result = predictor.predict(sample_features)

    print("COSMICWATCH PREDICTION")
    print("----------------------")
    print(f"Predicted relative velocity: {result['predicted_v_rel']:.6f}")
    print(f"Model: {result['model']}")
