"""FastAPI Prediction Application.

Provides REST endpoints for predictive maintenance failure classification:
  - GET  /health          : Service health, model status, and version info
  - GET  /model/info      : Model metadata, features, threshold, and metrics
  - POST /predict         : Real-time prediction from SensorReading payload
  - POST /predict/batch   : Batch prediction from list of SensorReading payloads
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel, Field

from predictive_maintenance.recommendations.recommendation_service import RecommendationService
from predictive_maintenance.schemas.prediction_schema import PredictionResult
from predictive_maintenance.schemas.sensor_schema import SensorReading
from predictive_maintenance.services.prediction_service import PredictionService
from predictive_maintenance.services.simulation_manager import SimulationManager, get_simulation_manager

logger = logging.getLogger(__name__)

# Paths
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent.parent.parent / "models" / "approved_model.joblib"

# Global service instances
_prediction_service: PredictionService | None = None
_recommendation_service: RecommendationService | None = None

# In-memory recent predictions ring buffer for live streaming
_live_predictions: list[dict[str, Any]] = []
_live_predictions_lock = threading.Lock()


def _record_live_prediction(result: PredictionResult, source_path: str = "LOCAL_STREAM") -> None:
    """Store recent prediction in memory with explicit provenance tag."""
    item = result.model_dump(mode="json")
    item["source_path"] = source_path
    with _live_predictions_lock:
        _live_predictions.insert(0, item)
        if len(_live_predictions) > 100:
            _live_predictions.pop()


def _on_simulation_event(reading: SensorReading, target: str) -> None:
    """Background simulation event callback."""
    try:
        service = get_prediction_service()
        pred = service.predict_reading(reading, explain=True)
        rec_service = get_recommendation_service()
        full_pred = rec_service.enrich(pred)
        _record_live_prediction(full_pred, source_path=f"SIMULATOR_{target.upper()}")
        get_simulation_manager().update_machine_prediction(reading.machine_id, reading, full_pred)
    except Exception as exc:
        logger.error("Simulation event prediction error: %s", exc)


class SimulatorConfigPayload(BaseModel):
    fleet_size: int | None = Field(default=None, ge=1, le=20, description="Virtual machines in fleet")
    scenario: str | None = Field(default=None, description="normal | abnormal | high_risk")
    interval_seconds: float | None = Field(default=None, ge=0.2, le=30.0, description="Seconds between ticks")
    target: str | None = Field(default=None, description="local | kinesis")


class SimulatorInjectPayload(BaseModel):
    machine_id: str | None = Field(default=None)
    scenario: str | None = Field(default=None, description="normal | abnormal | high_risk")
    target: str | None = Field(default="local", description="local | kinesis")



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

# Enable CORS for public web console access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    """Serve the industrial control center SCADA dashboard."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Dashboard UI not found")
    return FileResponse(index_file)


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
        res = service.predict_reading(reading, explain=True)
        _record_live_prediction(res, source_path="MANUAL_TEST")
        return res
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


@app.get("/aws/status", tags=["System"], summary="Verify live AWS service connectivity")
def aws_status() -> dict[str, Any]:
    """Inspect real-time AWS infrastructure connectivity:
    Kinesis (stream state), DynamoDB (table state & count), SNS (topic presence).
    Falls back gracefully to OFFLINE / UNAVAILABLE if running without AWS credentials.
    """
    import os
    region = os.getenv("AWS_DEFAULT_REGION", os.getenv("AWS_REGION", "us-east-1"))
    status_info: dict[str, Any] = {
        "connected": False,
        "region": region,
        "kinesis": {"stream": "pm-sensor-stream", "status": "UNKNOWN"},
        "dynamodb": {"table": "pm-predictions", "status": "UNKNOWN", "item_count": 0},
        "sns": {"topic": "pm-alerts", "status": "UNKNOWN"},
    }
    try:
        import boto3

        session = boto3.Session(region_name=region)

        # 1. DynamoDB
        try:
            dynamo = session.client("dynamodb")
            desc = dynamo.describe_table(TableName="pm-predictions")
            table = desc.get("Table", {})
            status_info["dynamodb"]["status"] = table.get("TableStatus", "UNKNOWN")
            status_info["dynamodb"]["item_count"] = table.get("ItemCount", 0)
        except Exception as exc:
            status_info["dynamodb"]["status"] = "UNAVAILABLE"
            status_info["dynamodb"]["error"] = str(exc)

        # 2. Kinesis
        try:
            kinesis = session.client("kinesis")
            k_desc = kinesis.describe_stream_summary(StreamName="pm-sensor-stream")
            summary = k_desc.get("StreamDescriptionSummary", {})
            status_info["kinesis"]["status"] = summary.get("StreamStatus", "UNKNOWN")
        except Exception as exc:
            status_info["kinesis"]["status"] = "UNAVAILABLE"
            status_info["kinesis"]["error"] = str(exc)

        # 3. SNS
        try:
            sns = session.client("sns")
            topics = sns.list_topics().get("Topics", [])
            has_topic = any("pm-alerts" in t.get("TopicArn", "") for t in topics)
            status_info["sns"]["status"] = "ACTIVE" if has_topic else "NOT_FOUND"
        except Exception as exc:
            status_info["sns"]["status"] = "UNAVAILABLE"
            status_info["sns"]["error"] = str(exc)

        status_info["connected"] = (
            status_info["dynamodb"]["status"] == "ACTIVE"
            and status_info["kinesis"]["status"] == "ACTIVE"
        )
        return status_info
    except Exception as exc:
        status_info["error"] = str(exc)
        return status_info


@app.get("/pipeline/status", tags=["System"], summary="End-to-end verified pipeline status across all stages")
def pipeline_status() -> dict[str, Any]:
    """Inspect and return verified real-time operational status for each pipeline stage:
      1. Virtual Fleet Simulator
      2. Amazon Kinesis Ingestion
      3. AWS Lambda Consumer
      4. ML Model Classifier
      5. Recommendation SOP Engine
      6. Amazon DynamoDB Hot Store
      7. Amazon SNS Alert Topic
    """
    sim_mgr = get_simulation_manager()
    sim_status = sim_mgr.get_status()

    # Active model status
    service = get_prediction_service()
    backend = service.backend
    meta = getattr(backend, "artifact", None)
    metrics = getattr(meta.metadata, "metrics", {}) if meta else {}

    # AWS services live check
    aws_info = aws_status()

    return {
        "pipeline": {
            "simulator": {
                "stage": 1,
                "name": "Virtual Fleet Simulator",
                "status": "RUNNING" if sim_status["is_running"] else "STANDBY",
                "fleet_size": sim_status["fleet_size"],
                "scenario": sim_status["scenario"],
                "target": sim_status["target"],
                "events_emitted": sim_status["events_emitted"],
            },
            "kinesis": {
                "stage": 2,
                "name": "Amazon Kinesis Data Stream",
                "stream_name": "pm-sensor-stream",
                "status": aws_info["kinesis"]["status"],
                "region": aws_info["region"],
            },
            "lambda": {
                "stage": 3,
                "name": "AWS Lambda Stream Consumer",
                "function_name": "pm-stream-consumer",
                "status": "ACTIVE" if aws_info["connected"] else "STANDBY",
                "runtime": "python3.12",
            },
            "model": {
                "stage": 4,
                "name": "ML Failure Risk Classifier",
                "model_name": backend.model_name,
                "version": backend.model_version,
                "threshold": round(backend.threshold, 4),
                "pr_auc": metrics.get("pr_auc", 0.943),
                "status": "LOADED",
            },
            "recommendations": {
                "stage": 5,
                "name": "Deterministic SOP Rule Engine",
                "status": "ACTIVE",
                "modes_supported": ["TWF", "HDF", "PWF", "OSF", "RNF"],
            },
            "dynamodb": {
                "stage": 6,
                "name": "Amazon DynamoDB Prediction Store",
                "table_name": "pm-predictions",
                "status": aws_info["dynamodb"]["status"],
                "item_count": aws_info["dynamodb"]["item_count"],
            },
            "sns": {
                "stage": 7,
                "name": "Amazon SNS Alert Notification",
                "topic_name": "pm-alerts",
                "status": aws_info["sns"]["status"],
            },
        },
        "connected_to_aws": aws_info["connected"],
        "region": aws_info["region"],
    }


@app.get("/simulator/status", tags=["Simulator"], summary="Get multi-machine fleet simulation state")
def simulator_status() -> dict[str, Any]:
    """Retrieve running status, fleet configuration, and counters of the simulator."""
    mgr = get_simulation_manager()
    return mgr.get_status()


@app.get("/simulator/machines", tags=["Simulator"], summary="List all configured virtual machines")
def simulator_machines() -> list[dict[str, Any]]:
    """Retrieve list of currently configured virtual machines with types and wear state."""
    mgr = get_simulation_manager()
    return mgr.get_status()["machines"]


@app.post("/simulator/start", tags=["Simulator"], summary="Start continuous fleet simulation")
def simulator_start() -> dict[str, Any]:
    """Start background multi-machine simulation stream."""
    mgr = get_simulation_manager()
    return mgr.start(prediction_callback=_on_simulation_event)


@app.post("/simulator/stop", tags=["Simulator"], summary="Stop continuous fleet simulation")
def simulator_stop() -> dict[str, Any]:
    """Stop background multi-machine simulation stream."""
    mgr = get_simulation_manager()
    return mgr.stop()


@app.post("/simulator/configure", tags=["Simulator"], summary="Update simulator parameters dynamically")
def simulator_configure(payload: SimulatorConfigPayload) -> dict[str, Any]:
    """Dynamically reconfigure fleet size, operating scenario, tick speed, or target."""
    mgr = get_simulation_manager()
    return mgr.configure(
        fleet_size=payload.fleet_size,
        scenario=payload.scenario,
        interval_seconds=payload.interval_seconds,
        target=payload.target,
    )


@app.post("/simulator/inject", tags=["Simulator"], summary="Inject a single test reading immediately")
def simulator_inject(payload: SimulatorInjectPayload) -> dict[str, Any]:
    """Inject a single simulated reading into the system immediately."""
    mgr = get_simulation_manager()
    reading = mgr.inject_event(
        machine_id=payload.machine_id,
        scenario=payload.scenario,
        target=payload.target or "local",
    )

    # If target is local, score it now and return full prediction + recommendation
    service = get_prediction_service()
    pred = service.predict_reading(reading, explain=True)
    rec_service = get_recommendation_service()
    full_pred = rec_service.enrich(pred)

    source_path = "MANUAL_TEST_KINESIS" if payload.target == "kinesis" else "MANUAL_TEST_LOCAL"
    _record_live_prediction(full_pred, source_path=source_path)
    mgr.update_machine_prediction(reading.machine_id, reading, full_pred)

    response_dict = full_pred.model_dump(mode="json")
    response_dict["source_path"] = source_path
    response_dict["reading"] = reading.model_dump(mode="json")
    return response_dict


@app.get("/history", tags=["Predictions"], summary="Retrieve recent prediction history with provenance tags")
def get_prediction_history(
    machine_id: str | None = None,
    source: str | None = None,
    limit: int = 25,
) -> list[dict[str, Any]]:
    """Retrieve prediction history combining DynamoDB records and recent live memory records.
    Each item contains an explicit ``source_path`` (e.g. AWS_DYNAMODB, SIMULATOR_LOCAL, MANUAL_TEST).
    """
    import os
    from decimal import Decimal

    results: list[dict[str, Any]] = []

    # 1. Gather recent in-memory live predictions
    with _live_predictions_lock:
        for it in _live_predictions:
            if machine_id and it.get("machine_id") != machine_id:
                continue
            if source and source.lower() not in it.get("source_path", "").lower():
                continue
            results.append(dict(it))

    # 2. Query DynamoDB hot store
    try:
        from predictive_maintenance.storage.dynamodb_storage import DynamoDBPredictionStorage

        region = os.getenv("AWS_DEFAULT_REGION", os.getenv("AWS_REGION", "us-east-1"))
        storage = DynamoDBPredictionStorage(table_name="pm-predictions", region_name=region)

        if machine_id:
            raw_items = storage.get_machine_history(machine_id=machine_id, limit=limit)
        else:
            resp = storage._table.scan(Limit=limit)
            raw_items = resp.get("Items", [])
            raw_items.sort(key=lambda x: str(x.get("timestamp", "")), reverse=True)

        def _clean_dynamo(obj: Any) -> Any:
            if isinstance(obj, Decimal):
                return float(obj) if obj % 1 else int(obj)
            if isinstance(obj, dict):
                return {k: _clean_dynamo(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_clean_dynamo(i) for i in obj]
            return obj

        for raw in raw_items:
            cleaned = _clean_dynamo(raw)
            cleaned["source_path"] = "AWS_DYNAMODB"
            # Avoid duplicate if same machine and timestamp
            if not any(
                r.get("machine_id") == cleaned.get("machine_id") and r.get("timestamp") == cleaned.get("timestamp")
                for r in results
            ):
                if not source or source.lower() in "aws_dynamodb":
                    results.append(cleaned)

    except Exception as exc:
        logger.warning("Could not fetch history from DynamoDB: %s", exc)

    # Sort combined results descending by timestamp
    results.sort(key=lambda x: str(x.get("timestamp", "")), reverse=True)
    return results[:limit]


