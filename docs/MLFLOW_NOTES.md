# Local MLflow notes

## Tracking store

The project uses a local SQLite tracking database at `mlflow.db` in the
project root. Artifacts are written to the local `mlruns/` directory when
training or evaluation scripts run.

Start the UI from the project root:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open http://127.0.0.1:5000.

## Experiments and runs

The experiment `CosmicWatch-PyTorch-Regression` contains the training and
evaluation runs. The final selected run is named
`cosmicwatch-final-selected-model`.

If `mlflow` is not available inside the virtual environment, install it with:

```bash
pip install mlflow
```

## Artifact paths

The checked-in `mlflow.db` was created on a Windows machine, so earlier runs
reference artifact paths under `D:/...`. Those artifact files are not present
on Linux. Re-running a training or evaluation script locally logs new runs
with local artifact paths.
