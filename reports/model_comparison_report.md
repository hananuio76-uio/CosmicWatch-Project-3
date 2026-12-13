# CosmicWatch - Model Comparison Report

## 1. Experiment Overview

This report compares the baseline and Optuna-optimized
PyTorch regression models using the same test dataset.

## 2. Model Performance

| Metric | Baseline | Optimized | Better Model |
|---|---:|---:|---|
| TEST_MAE | 3.455034 | 3.505536 | Baseline |
| TEST_MSE | 21.508642 | 21.872513 | Baseline |
| TEST_RMSE | 4.637741 | 4.676806 | Baseline |
| TEST_R2 | 0.170603 | 0.156571 | Baseline |

## 3. Relative Performance Change

- **TEST_MAE:** 1.46% increase.
- **TEST_MSE:** 1.69% increase.
- **TEST_RMSE:** 0.84% increase.
- **TEST_R2:** 0.014031 decrease in R².

## 4. Hyperparameter Configuration

### Baseline Model

- Hidden layers: 64 → 32
- Learning rate: 0.001
- Batch size: 32

### Optimized Model

- hidden_1: 64
- hidden_2: 64
- learning_rate: 0.002987810725373314
- batch_size: 16
- dropout_rate: 0.02468188217451233
- weight_decay: 0.00333597821310012
- epochs: 100
- optimizer: Adam
- loss_function: MSELoss
- random_state: 42

## 5. Experimental Conclusion

The baseline model achieved better performance on all four
test metrics in this experiment.

Although Optuna improved the validation objective, the
optimized model did not achieve better generalization on
the held-out test dataset.

The baseline model is therefore the current best model
based on test-set performance.

## 6. MLflow Run References

- Baseline Run ID: `6b12d69afbae4f8f877c13419a5c513b`
- Optimized Run ID: `33676e6c83e54c54a5c83058462b6e52`

Generated directly from MLflow experiment data.