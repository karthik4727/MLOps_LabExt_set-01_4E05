"""FastAPI inference service for Student Performance Prediction (SET 1)."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.config import BEST_MODEL_PATH, FEATURE_COLUMNS

MODEL_PATH_ENV_DEFAULT = BEST_MODEL_PATH


class StudentFeatures(BaseModel):
    """Input schema matching the 5 student performance predictor features."""

    study_hours: float = Field(..., ge=0, le=24, description="Daily study hours")
    attendance_pct: float = Field(..., ge=0, le=100, description="Attendance percentage (0-100)")
    assignment_score: float = Field(..., ge=0, le=100, description="Assignment score (0-100)")
    internal_marks: float = Field(..., ge=0, le=100, description="Internal exam marks (0-100)")
    internet_access: Literal["yes", "no"] = Field(..., description="Home internet access ('yes' or 'no')")

    @field_validator("internet_access", mode="before")
    @classmethod
    def normalize_internet_access(cls, value: Any) -> str:
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"yes", "no"}:
                return normalized
        raise ValueError("internet_access must be 'yes' or 'no'")


class PredictionResponse(BaseModel):
    """Prediction response payload with class label and class probabilities."""

    predicted_result: str
    probabilities: dict[str, float] | None = None
    model_loaded: str


def load_trained_pipeline(model_path: Path = MODEL_PATH_ENV_DEFAULT) -> Any:
    """Load persisted joblib preprocessing-and-model pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model artifact not found at {model_path}")
    return joblib.load(model_path)


model_store: dict[str, Any] = {"pipeline": None, "path": str(MODEL_PATH_ENV_DEFAULT)}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the saved model pipeline on startup if available."""
    if MODEL_PATH_ENV_DEFAULT.exists():
        model_store["pipeline"] = load_trained_pipeline(MODEL_PATH_ENV_DEFAULT)
    yield


app = FastAPI(
    title="Student Performance Prediction API",
    description="MLOps SET 1 FastAPI service predicting student pass/fail risk.",
    version="1.0.0",
    lifespan=lifespan,
)


def _get_pipeline() -> Any:
    if model_store["pipeline"] is None:
        if MODEL_PATH_ENV_DEFAULT.exists():
            model_store["pipeline"] = load_trained_pipeline(MODEL_PATH_ENV_DEFAULT)
        else:
            raise HTTPException(
                status_code=503,
                detail="Model artifact is not loaded. Run the training pipeline first.",
            )
    return model_store["pipeline"]


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Return service health and model readiness status."""
    model_ready = model_store["pipeline"] is not None or MODEL_PATH_ENV_DEFAULT.exists()
    return {
        "status": "healthy" if model_ready else "degraded",
        "model_loaded": model_store["pipeline"] is not None,
        "model_artifact_exists": MODEL_PATH_ENV_DEFAULT.exists(),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_student_performance(payload: StudentFeatures) -> PredictionResponse:
    """Predict whether a student will pass or fail based on academic indicators."""
    pipeline = _get_pipeline()
    input_df = pd.DataFrame([payload.model_dump()])[FEATURE_COLUMNS]

    prediction = str(pipeline.predict(input_df)[0])
    probabilities: dict[str, float] | None = None
    if hasattr(pipeline, "predict_proba") and hasattr(pipeline, "classes_"):
        probs = pipeline.predict_proba(input_df)[0]
        probabilities = {
            str(cls): round(float(prob), 4)
            for cls, prob in zip(pipeline.classes_, probs)
        }

    classifier = (
        pipeline.named_steps.get("classifier", pipeline)
        if hasattr(pipeline, "named_steps")
        else pipeline
    )
    return PredictionResponse(
        predicted_result=prediction,
        probabilities=probabilities,
        model_loaded=type(classifier).__name__,
    )
