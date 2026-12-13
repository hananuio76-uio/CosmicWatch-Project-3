# CosmicWatch — Setup and Installation Guide

This guide explains how to configure, install, run, and test the CosmicWatch Deep Learning Lab project on Windows.

## 1. Prerequisites

Recommended environment:

| Requirement | Version / Configuration |
|---|---|
| Operating System | Windows 10/11 |
| Python | 3.15.2 (tested environment) |
| Package Manager | pip |
| PyTorch | 2.15.0+cpu |
| Hardware | CPU |
| Git | Recommended |

The project has been developed and tested using a CPU-only PyTorch environment. A CUDA-enabled GPU is not required.

## 2. Project Setup

Open PowerShell and navigate to the project directory:

```powershell
cd "D:\Final python Etl\CosmicWatch-Project-3"
```

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation because of its execution policy, use the virtual environment's Python executable directly:

```powershell
.\.venv\Scripts\python.exe --version
```

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

## 3. Install Dependencies

Install the CPU-only PyTorch build:

```powershell
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining project dependencies:

```powershell
python -m pip install -r requirements.txt
```

**Note:** The commands above reflect the project's tested environment. Python wheel availability can vary by Python version and platform. If installation reports that a package or wheel is unavailable, check that package's compatibility before changing the pinned version.

## 4. Verify Installation

Check the Python version:

```powershell
python --version
```

Check PyTorch and CPU availability:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

Expected environment characteristics:

- PyTorch version: `2.15.0+cpu`
- CUDA availability: `False`

Check the main dependencies:

```powershell
python -c "import numpy, pandas, sklearn, mlflow, optuna, fastapi, uvicorn, pydantic, joblib, matplotlib; print('All main dependencies imported successfully')"
```

## 5. Project Data and Model Files

Confirm that the dataset exists:

```text
data/asteroid_ml_dataset.csv
```

The project uses the following saved model artifacts:

```text
models/
├── final_model.pth
├── final_model_metadata.json
└── final_scaler.joblib
```

These files are required for loading the final trained model and generating predictions.

If you are running inference or the API, make sure the model artifacts are present before starting the application.

## 6. Train the Model

Run commands from the project root.

### Standard Training

```powershell
python -m src.training.train
```

### Final Model Training

```powershell
python -m src.training.train_best
```

### Additional Training Experiments

Log-target experiment:

```powershell
python -m src.training.train_log_target
```

Reduced-feature experiment:

```powershell
python -m src.training.train_reduced
```

Weighted training experiment:

```powershell
python -m src.training.train_weighted
```

These scripts represent separate experiments. You do not need to execute all of them to use the saved final model.

## 7. Hyperparameter Optimization

Run Optuna optimization:

```powershell
python -m src.tuning.optuna_tuning
```

Optuna explores different hyperparameter configurations to investigate their effect on model performance.

## 8. Experiment Tracking with MLflow

Start the MLflow tracking interface:

```powershell
python -m mlflow ui
```

Open the following address in your browser:

```text
http://127.0.0.1:5000
```

MLflow provides an interface for inspecting recorded experiments, parameters and metrics.

Keep the terminal running while using the MLflow interface.

## 9. Run the FastAPI Application

Start the API server:

```powershell
python -m uvicorn src.api.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | API health check |
| POST | `/predict` | Single asteroid prediction |
| POST | `/predict/batch` | Batch predictions |
| GET | `/model-info` | Model information |

The API uses the saved model and scaler artifacts to process prediction requests.

## 10. Run Tests

The project uses Python's built-in `unittest` framework.

Run API tests:

```powershell
python -m src.api.test_api
```

Run inference tests:

```powershell
python -m src.inference.test_inference
```

The tests cover prediction behavior, input validation, batch inference and invalid requests.

Previously verified results:

- API tests: 9 passed.
- Inference tests: 13 passed.

Run the tests again after changing the project code to verify that the current environment still passes.

## 11. Run Inference

The inference modules are located in:

```text
src/inference/
├── predict.py
├── batch_predict.py
└── test_inference.py
```

These modules provide single-record and batch prediction functionality.

For API-based inference, use the `/predict` and `/predict/batch` endpoints.

## 12. Common Issues

### PowerShell activation is blocked

If PowerShell prevents virtual environment activation, use:

```powershell
.\.venv\Scripts\python.exe
```

You can also use this executable directly for installation:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### PyTorch installation fails

Check your Python version and wheel compatibility.

The project uses CPU-only PyTorch, so install from the official CPU wheel index:

```powershell
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

### API cannot load the model

Check that these files exist:

```text
models/final_model.pth
models/final_scaler.joblib
models/final_model_metadata.json
```

Also verify that the API is being started from the project root.

### API port is already in use

If port 8000 is occupied, start the API on another port:

```powershell
python -m uvicorn src.api.main:app --reload --port 8001
```

Then open:

```text
http://127.0.0.1:8001/docs
```

### Module import errors

Make sure the terminal is in the project root and that the virtual environment is being used.

Check the active Python executable:

```powershell
python -c "import sys; print(sys.executable)"
```

## 13. Development Notes

- Run project commands from the root directory.
- Keep the dataset in the expected `data/` location.
- Do not delete the saved model artifacts if you need the existing model for inference.
- Store new experiment outputs in the appropriate project directories.
- Use MLflow to inspect experiments rather than relying only on terminal output.
- Re-run tests after modifying preprocessing, model, inference or API code.

## 14. Project Documentation

For the project overview, dataset details, model architecture, evaluation results and project structure, see:

[README.md](README.md)

---

**CosmicWatch — Deep Learning Lab**

PyTorch-based asteroid relative velocity prediction using neural networks, experiment tracking, model evaluation and FastAPI.
