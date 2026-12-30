# CosmicWatch — Deep Learning Asteroid Observatory

An end-to-end data science and deep learning project for analyzing asteroid close approaches and predicting their relative velocity using PyTorch.

CosmicWatch combines data engineering, exploratory data analysis, deep learning, model experimentation, API development, and an interactive web dashboard into one integrated application.

---

## 1. Project Overview

CosmicWatch Project 3 extends the original asteroid close-approach analysis pipeline into a deep learning application.

The project uses historical asteroid close-approach data to train a neural network that predicts asteroid relative velocity (`v_rel`) from seven input features.

The system consists of:

- Data extraction and preprocessing
- Exploratory data analysis
- Deep learning model development using PyTorch
- Hyperparameter optimization with Optuna
- Experiment tracking with MLflow
- Model evaluation and diagnostics
- FastAPI inference service
- Next.js analytics dashboard

**Important:** The model is an educational and experimental prediction system. It is not an operational asteroid-impact prediction or hazard-assessment system.

---

## 2. Project Objectives

- Build a reproducible data processing pipeline.
- Analyze asteroid close-approach characteristics.
- Develop a neural network for relative-velocity prediction.
- Compare and evaluate model configurations.
- Track experiments and optimize hyperparameters.
- Expose trained-model predictions through a REST API.
- Develop a professional dashboard for data exploration and model analysis.
- Integrate the complete system into one application.

---

## 3. Dataset

The project uses an asteroid close-approach dataset containing **3,461 records**.

The dataset contains eight columns:

| Feature | Description |
|---|---|
| `dist` | Close-approach distance |
| `dist_min` | Minimum distance |
| `dist_max` | Maximum distance |
| `v_rel` | Relative velocity (prediction target) |
| `h` | Absolute magnitude |
| `year` | Close-approach year |
| `month` | Close-approach month |
| `day` | Close-approach day |

### Dataset configuration

- Total records: 3,461
- Input features: 7
- Prediction target: `v_rel`
- Training records: 2,765
- Testing records: 692

The target variable is separated from the seven input features during model preparation.

---

## 4. ETL and Data Processing

The ETL pipeline prepares asteroid close-approach data for analysis and machine learning.

Main stages:

1. **Extract:** Retrieve asteroid close-approach information from the NASA JPL Close-Approach Data API.
2. **Transform:** Clean, validate, and prepare the extracted records.
3. **Load:** Store the processed data and database records for subsequent analysis and model development.

The pipeline also includes data verification and validation to check record counts, field availability, and data quality.

---

## 5. Deep Learning Model

CosmicWatch uses a fully connected feedforward neural network developed with PyTorch.

### Model architecture

```text
Input Layer: 7 Features
        |
        v
Fully Connected Layer (128 neurons)
        |
       ReLU
        |
      Dropout
        |
        v
Fully Connected Layer (64 neurons)
        |
       ReLU
        |
      Dropout
        |
        v
Output Layer (1 neuron)
        |
        v
Predicted Relative Velocity
```

### Architecture details

| Component | Configuration |
|---|---|
| Input features | 7 |
| Hidden layer 1 | 128 neurons |
| Hidden layer 2 | 64 neurons |
| Output neurons | 1 |
| Activation | ReLU |
| Dropout | 0.1 |
| Optimizer | Adam |
| Best epoch | 61 |
| Trainable parameters | 9,345 |

The input features are standardized using a saved StandardScaler before being passed to the neural network.

### Saved model artifacts

- `models/final_model.pth`
- `models/final_scaler.joblib`
- `models/final_model_metadata.json`

---

## 6. Model Training and Experimentation

The project uses multiple tools to support training, optimization, and experiment tracking.

**PyTorch**
- Neural network implementation
- Model training
- Validation and testing
- Model checkpointing

**Optuna**
- Hyperparameter optimization
- Trial management
- Configuration comparisons

**MLflow**
- Experiment tracking
- Training metrics
- Run comparisons
- Experiment history

The project also investigates architecture configurations, regularization, feature ablation, and prediction errors across velocity ranges.

---

## 7. Model Evaluation

The final model's reported test metrics are:

| Metric | Result |
|---|---:|
| MAE | 3.4639 |
| MSE | 21.3824 |
| RMSE | 4.6241 |
| R² Score | 0.1755 |

### Interpretation

The model demonstrates limited predictive performance.

An R² score of approximately 0.1755 indicates that the model explains only a modest proportion of the variation in the target variable.

These results are presented transparently rather than overstating model performance.

**Evaluation limitation:** The test partition was inspected during exploratory experimentation. Therefore, it should not be described as a completely untouched final holdout set.

---

## 8. FastAPI Backend

The trained model is exposed through a FastAPI service.

The backend loads the saved neural network and scaler and provides prediction functionality through REST endpoints.

### Available endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Backend health check |
| POST | `/predict` | Single prediction |
| POST | `/predict/batch` | Batch predictions |
| GET | `/model-info` | Model information |

Batch prediction supports up to 500 records.

### Run the backend independently

From the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

Health endpoint:

```text
http://127.0.0.1:8000/health
```

---

## 9. Web Dashboard

The CosmicWatch dashboard is developed using:

- Next.js 16
- React 19
- TypeScript
- Tailwind CSS 4
- Recharts
- Lucide React

It connects to the existing FastAPI backend for live inference while using generated JSON snapshots for read-only analytics.

### Dashboard pages

| Page | Description |
|---|---|
| Overview | Project KPIs, model performance, charts, and summaries |
| Dataset Explorer | Dataset browsing, filtering, distributions, and correlations |
| Model Architecture | Neural network structure, layers, and training configuration |
| Experiments & Tuning | Experiment tracking, Optuna trials, and model comparisons |
| Model Evaluation | Performance metrics, residual analysis, and error diagnostics |
| Prediction Lab | Single and batch predictions through FastAPI |
| About Project | Objectives, methodology, technologies, and limitations |

---

## 10. Project Structure

```text
CosmicWatch-Project-3/
│
├── frontend/
│   ├── src/
│   │   ├── app/
│   │   ├── components/
│   │   └── lib/
│   ├── public/
│   ├── scripts/
│   │   └── dev-with-backend.mjs
│   ├── package.json
│   ├── next.config.ts
│   └── README.md
│
├── src/
│   ├── api/
│   │   └── main.py
│   └── ...
│
├── data/
│   └── asteroid_ml_dataset.csv
│
├── models/
│   ├── final_model.pth
│   ├── final_scaler.joblib
│   └── final_model_metadata.json
│
├── reports/
│
├── requirements.txt
├── .venv/
└── README.md
```

The `.venv/` directory contains the local Python environment and should not be committed to Git.

---

## 11. Installation and Local Setup

### Prerequisites

- Python
- Node.js
- npm
- Git

### Step 1 — Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd CosmicWatch-Project-3
```

### Step 2 — Set up the Python environment

If the project environment has not already been created:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 3 — Install frontend dependencies

```powershell
cd frontend
npm install
```

### Step 4 — Configure environment variables

Create `frontend/.env.local`:

```env
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
API_URL=http://127.0.0.1:8000
```

### Step 5 — Start the complete application

From the frontend directory:

```powershell
npm run dev
```

The combined development script automatically:

1. Starts the existing FastAPI backend.
2. Waits for the backend health endpoint.
3. Starts the Next.js dashboard.

You do not need to open a separate terminal for the backend.

### Local application URLs

| Service | URL |
|---|---|
| Dashboard | http://localhost:3000 |
| FastAPI | http://127.0.0.1:8000 |
| API documentation | http://127.0.0.1:8000/docs |
| API health | http://127.0.0.1:8000/health |

Press `Ctrl + C` to stop the development processes.

---

## 12. Production Deployment

The frontend and backend are deployed independently.

### Frontend

The Next.js application can be deployed through Vercel.

Configure the environment variable:

```env
NEXT_PUBLIC_API_URL=https://YOUR_BACKEND_URL
```

Set the Vercel project root directory to:

```text
frontend
```

### Backend

The FastAPI application requires a Python hosting environment such as Render, Railway, Fly.io, or a VPS.

The hosting environment must contain:

- Python dependencies
- `src/`
- `models/`
- Any required data or configuration files

Start the service using the host-provided port:

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port $PORT
```

For a hosted backend, configure CORS to allow requests from the deployed frontend domain.

**Deployment note:** Deploying the frontend does not automatically deploy the Python backend. Both services must be available for live predictions.

---

## 13. Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python, TypeScript, JavaScript |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Deep learning | PyTorch |
| Hyperparameter tuning | Optuna |
| Experiment tracking | MLflow |
| API development | FastAPI, Uvicorn |
| Frontend | Next.js, React |
| Styling | Tailwind CSS |
| Visualization | Matplotlib, Recharts |
| Database / tracking | SQLite |
| Deployment | Vercel, Python hosting |

---

## 14. Limitations and Future Improvements

### Current limitations

- The model has modest predictive performance.
- The evaluation partition was inspected during experimentation.
- Rare high-velocity observations remain challenging.
- Dashboard analytics are generated from saved project artifacts and need regeneration after pipeline changes.
- Live prediction functionality depends on the availability of the FastAPI service.

### Future improvements

- Collect additional historical asteroid observations.
- Improve feature engineering.
- Investigate alternative neural network architectures.
- Improve performance on rare velocity ranges.
- Perform evaluation using a genuinely untouched holdout dataset.
- Add more advanced experiment comparisons.
- Improve model interpretability and uncertainty estimation.

---

## 15. Project Philosophy

CosmicWatch demonstrates an end-to-end data science and AI engineering workflow.

Rather than focusing only on model training, the project integrates data collection, validation, experimentation, evaluation, API development, and frontend visualization.

The objective is to demonstrate how a machine learning model can become part of a complete, reproducible software application while communicating its limitations honestly.

---

## 16. Local Linux Notes

For verified Linux setup, run, and test commands, see [docs/LOCAL_SETUP_LINUX.md](docs/LOCAL_SETUP_LINUX.md).

---

**CosmicWatch — Deep Learning Observatory**

*From asteroid data to predictive intelligence.*
