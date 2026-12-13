
import torch
import torch.nn as nn


class AsteroidRegressor(nn.Module):
    """
    Feedforward neural network for asteroid
    relative velocity regression.
    """

    def __init__(
        self,
        input_features=7,
        hidden_1=64,
        hidden_2=32,
        dropout_rate=0.0,
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_features, hidden_1),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            nn.Linear(hidden_1, hidden_2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            nn.Linear(hidden_2, 1),
        )

    def forward(self, x):
        return self.network(x)
