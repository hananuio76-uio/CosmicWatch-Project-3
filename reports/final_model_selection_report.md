# CosmicWatch Final Model Selection

## Selected configuration

- Architecture: 7 → 128 → 64 → 1
- Activation: ReLU
- Dropout: 0.1
- Weight decay: 0.0
- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 32
- Maximum epochs: 100
- Random seed: 42

## Model selection

The selected configuration was chosen because it achieved the
lowest mean validation RMSE in the five-seed regularization
experiment.

Five-seed mean validation RMSE: 4.612154

The improvement over the unregularized wide control
(4.616101) is very small and should not be interpreted as
a decisive performance gain.

## Final training

- Best validation RMSE: 4.818855
- Best epoch: 61

## Test partition evaluation

| Metric | Result |
|---|---:|
| MAE | 3.463906 |
| MSE | 21.382418 |
| RMSE | 4.624113 |
| R² | 0.175470 |

## Important limitations

1. The test partition has been inspected repeatedly during
   previous exploratory experiments. It is not an untouched
   final test set.

2. Feature selection and model configuration decisions used
   validation results from repeated experiments.

3. The dataset contains relatively few high-velocity examples.
   Performance on extreme velocities remains a limitation.

4. This evaluation does not establish performance on future
   asteroid observations or an independent external dataset.

5. The selected configuration is a provisional engineering
   choice. Its validation advantage over other regularization
   configurations is very small.

## Saved artifacts

- models/final_model.pth
- models/final_scaler.joblib
- models/final_model_metadata.json
