# Local setup notes (Linux)

These are the steps used to verify the project on a Linux laptop.

## Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The training and experiment-tracking scripts also import `mlflow` (and
`optuna` for hyperparameter tuning). Install them when working on those parts:

```bash
pip install mlflow optuna
```

Install the dashboard dependencies:

```bash
cd frontend && npm install && cd ..
```

## Run the backend

```bash
.venv/bin/python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

- API docs: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

## Run the dashboard

In a separate terminal, with the backend running:

```bash
cd frontend
npx next dev
```

Dashboard: http://localhost:3000

## Tests

```bash
.venv/bin/python -m src.api.test_api
.venv/bin/python -m src.inference.test_inference
```
