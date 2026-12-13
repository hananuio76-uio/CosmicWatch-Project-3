from pathlib import Path
import json

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from src.inference.predict import AsteroidPredictor
from src.inference.batch_predict import BatchAsteroidPredictor


PROJECT_ROOT = Path(__file__).resolve().parents[2]

METADATA_PATH = (
    PROJECT_ROOT / "models" / "final_model_metadata.json"
)


app = FastAPI(
    title="CosmicWatch API",
    description=(
        "PyTorch-based asteroid relative velocity "
        "prediction service."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://cosmic-watch-project-3.vercel.app",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


class AsteroidInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dist: float = Field(ge=0)
    dist_min: float = Field(ge=0)
    dist_max: float = Field(ge=0)
    h: float
    year: int = Field(ge=1900, le=2200)
    month: int = Field(ge=1, le=12)
    day: int = Field(ge=1, le=31)


class BatchAsteroidInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[AsteroidInput] = Field(
        min_length=1,
        max_length=500,
    )


predictor = AsteroidPredictor()
batch_predictor = BatchAsteroidPredictor()


@app.get("/")
def root():
    return {
        "project": "CosmicWatch",
        "message": "Asteroid Relative Velocity Prediction API",
        "version": "1.0.0",
        "documentation": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": predictor.model is not None,
        "scaler_loaded": predictor.scaler is not None,
    }


@app.post("/predict")
def predict_asteroid(record: AsteroidInput):
    try:
        result = predictor.predict(
            record.model_dump()
        )

        return {
            "success": True,
            "prediction": result["predicted_v_rel"],
            "target": result["target"],
            "model": result["model"],
        }

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        ) from error


@app.post("/predict/batch")
def predict_batch(request: BatchAsteroidInput):
    try:
        records = [
            record.model_dump()
            for record in request.records
        ]

        results = batch_predictor.predict_batch(records)

        return {
            "success": True,
            "total_records": len(results),
            "predictions": results.to_dict(
                orient="records"
            ),
        }

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Batch prediction failed.",
        ) from error


@app.get("/model-info")
def model_info():
    if not METADATA_PATH.exists():
        raise HTTPException(
            status_code=500,
            detail="Model metadata not found.",
        )

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    return metadata
