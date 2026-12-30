# Local development FAQ

## The dashboard says "API offline"

Start the FastAPI backend from the project root and check it directly:

```bash
.venv/bin/python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/health
```

The dashboard expects the backend at `http://127.0.0.1:8000` by default.

## `ModuleNotFoundError: No module named 'torch'`

Make sure the virtual environment is active and run Python from it:

```bash
source .venv/bin/activate
python -c "import torch; print(torch.__version__)"
```

If `uvicorn` resolves to a global install instead of the virtual environment,
run it as a module:

```bash
.venv/bin/python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

## Training fails on `import mlflow` or `import optuna`

Those packages are only needed for training and experimentation:

```bash
pip install mlflow optuna
```

The FastAPI service and dashboard only require the runtime dependencies in
`requirements.txt`.

## Port 8000 or 3000 is already in use

Stop the previous server process, or run on another port:

```bash
.venv/bin/python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8001
```

For the dashboard, pass the API URL through `NEXT_PUBLIC_API_URL`.
