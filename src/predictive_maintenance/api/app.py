"""FastAPI Prediction Application.

Provides REST endpoints for predictive maintenance failure classification:
  - GET  /health          : Service health, model status, and version info
  - GET  /model/info      : Model metadata, features, threshold, and metrics
  - POST /predict         : Real-time prediction from SensorReading payload
  - POST /predict/batch   : Batch prediction from list of SensorReading payloads
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, status

from predictive_maintenance.recommendations.recommendation_service import RecommendationService
from predictive_maintenance.schemas.prediction_schema import PredictionResult
from predictive_maintenance.schemas.sensor_schema import SensorReading
from predictive_maintenance.services.prediction_service import PredictionService

logger = logging.getLogger(__name__)

# Default model path
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent.parent.parent / "models" / "approved_model.joblib"

# Global service instances
_prediction_service: PredictionService | None = None
_recommendation_service: RecommendationService | None = None


def get_recommendation_service() -> RecommendationService:
    """Retrieve or initialize the global recommendation service instance."""
    global _recommendation_service
    if _recommendation_service is None:
        _recommendation_service = RecommendationService()
    return _recommendation_service


def get_prediction_service(model_path: Path | str = DEFAULT_MODEL_PATH) -> PredictionService:
    """Retrieve or initialize the global prediction service instance."""
    global _prediction_service
    if _prediction_service is None:
        path = Path(model_path)
        if not path.exists():
            raise RuntimeError(f"Approved model not found at {path}. Train model first (Phase 4).")
        logger.info("Initializing PredictionService with model: %s", path)
        _prediction_service = PredictionService.from_local_model(path)
    return _prediction_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event: initialize model artifact on startup."""
    try:
        get_prediction_service()
        logger.info("FastAPI Prediction Service initialized successfully.")
    except Exception as exc:
        logger.warning("Model not loaded during startup: %s", exc)
    yield


app = FastAPI(
    title="Predictive Maintenance & Industrial Intelligence API",
    version="1.0.0",
    description="Real-time failure probability, risk classification, and SHAP explanations.",
    lifespan=lifespan,
)


@app.get("/health", tags=["System"])
def health_check() -> dict[str, Any]:
    """Health status and model deployment information."""
    try:
        service = get_prediction_service()
        return {
            "status": "healthy",
            "model_loaded": True,
            "model_name": service.backend.model_name,
            "model_version": service.backend.model_version,
            "decision_threshold": service.backend.threshold,
        }
    except Exception as exc:
        return {
            "status": "degraded",
            "model_loaded": False,
            "error": str(exc),
        }


@app.get("/model/info", tags=["Model"])
def model_info() -> dict[str, Any]:
    """Inspect active model metadata, features, and evaluation metrics."""
    service = get_prediction_service()
    backend = service.backend
    meta = getattr(backend, "artifact", None)
    return {
        "model_name": backend.model_name,
        "model_version": backend.model_version,
        "threshold": backend.threshold,
        "feature_names": backend.feature_names,
        "metrics": getattr(meta.metadata, "metrics", {}) if meta else {},
        "hyperparameters": getattr(meta.metadata, "hyperparameters", {}) if meta else {},
    }


@app.post(
    "/predict",
    response_model=PredictionResult,
    status_code=status.HTTP_200_OK,
    tags=["Predictions"],
    summary="Predict machine failure risk for a single sensor reading",
)
def predict_single(reading: SensorReading) -> PredictionResult:
    """Predict failure probability and risk for a single validated sensor reading.

    Request body is validated against the common Pydantic v2 ``SensorReading`` contract.
    Returns the standardized ``PredictionResult`` including SHAP explanations.
    """
    try:
        service = get_prediction_service()
        return service.predict_reading(reading, explain=True)
    except Exception as exc:
        logger.error("Prediction error: %s", exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@app.post(
    "/predict/batch",
    response_model=list[PredictionResult],
    status_code=status.HTTP_200_OK,
    tags=["Predictions"],
    summary="Predict machine failure risk for a batch of sensor readings",
)
def predict_batch(readings: list[SensorReading]) -> list[PredictionResult]:
    """Perform vectorized predictions across a batch of sensor readings."""
    try:
        service = get_prediction_service()
        return service.predict_batch(readings, explain=False)
    except Exception as exc:
        logger.error("Batch prediction error: %s", exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@app.post(
    "/recommend",
    response_model=PredictionResult,
    status_code=status.HTTP_200_OK,
    tags=["Recommendations"],
    summary="Enrich a PredictionResult with rule-based and KB-backed maintenance recommendations",
)
def recommend(result: PredictionResult) -> PredictionResult:
    """Attach maintenance recommendations to a PredictionResult.

    Accepts the output of ``POST /predict`` or ``POST /predict/batch``.
    Returns the same PredictionResult with the ``recommendation`` field populated:
      - ``rule_based_actions``: deterministic per-failure-mode action list (always present).
      - ``llm_explanation``: Bedrock Knowledge Base context (None when PM_RUN_MODE=local).
      - ``disclaimer``: always present to prevent misuse of AI output.
    """
    try:
        rec_service = get_recommendation_service()
        return rec_service.enrich(result)
    except Exception as exc:
        logger.error("Recommendation error: %s", exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))
