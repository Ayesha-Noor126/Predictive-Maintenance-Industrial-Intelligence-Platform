"""Tests for PredictionService and FastAPI Prediction API."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from predictive_maintenance.api.app import app
from predictive_maintenance.schemas.prediction_schema import PredictionResult, RiskLevel
from predictive_maintenance.schemas.sensor_schema import DataSource, MachineType, SensorReading
from predictive_maintenance.services.prediction_service import PredictionService

_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "approved_model.joblib"


@pytest.fixture
def sample_reading():
    return SensorReading(
        machine_id="M14860",
        timestamp=datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc),
        source=DataSource.SIMULATED_STREAM,
        machine_type=MachineType.MEDIUM,
        air_temperature_k=298.1,
        process_temperature_k=308.6,
        rotational_speed_rpm=1551.0,
        torque_nm=42.8,
        tool_wear_min=10.0,
        is_synthetic_metadata=False,
    )


@pytest.fixture
def high_risk_reading():
    # Extreme torque and tool wear -> Overstrain Failure
    return SensorReading(
        machine_id="M99999",
        timestamp=datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc),
        source=DataSource.SIMULATED_STREAM,
        machine_type=MachineType.LOW,
        air_temperature_k=304.0,
        process_temperature_k=313.0,
        rotational_speed_rpm=1200.0,
        torque_nm=75.0,
        tool_wear_min=240.0,
        is_synthetic_metadata=False,
    )


@pytest.fixture
def prediction_service():
    return PredictionService.from_local_model(_MODEL_PATH)


@pytest.fixture
def api_client():
    return TestClient(app)


# ------------------------------------------------------------------ Service #


class TestPredictionService:
    def test_predict_single_reading(self, prediction_service, sample_reading):
        result = prediction_service.predict_reading(sample_reading, explain=True)

        assert isinstance(result, PredictionResult)
        assert result.machine_id == "M14860"
        assert 0.0 <= result.failure_probability <= 1.0
        assert isinstance(result.risk_level, RiskLevel)
        assert result.risk_level is RiskLevel.LOW
        assert len(result.top_contributing_features) > 0
        assert result.model_version == "1.0.0"

    def test_predict_high_risk_reading(self, prediction_service, high_risk_reading):
        result = prediction_service.predict_reading(high_risk_reading, explain=True)

        assert result.failure_probability > 0.5
        assert result.risk_level in (RiskLevel.HIGH, RiskLevel.MEDIUM)
        assert len(result.possible_failure_modes) > 0

    def test_predict_batch(self, prediction_service, sample_reading, high_risk_reading):
        batch = [sample_reading, high_risk_reading]
        results = prediction_service.predict_batch(batch, explain=False)

        assert len(results) == 2
        assert results[0].machine_id == sample_reading.machine_id
        assert results[1].machine_id == high_risk_reading.machine_id


# ---------------------------------------------------------------------- API #


class TestFastAPIPredictionAPI:
    def test_health_endpoint(self, api_client):
        res = api_client.get("/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True
        assert data["model_name"] == "RandomForest"

    def test_model_info_endpoint(self, api_client):
        res = api_client.get("/model/info")
        assert res.status_code == 200
        data = res.json()
        assert data["model_name"] == "RandomForest"
        assert len(data["feature_names"]) == 11
        assert "metrics" in data

    def test_predict_endpoint_valid_payload(self, api_client, sample_reading):
        payload = sample_reading.model_dump(mode="json")
        res = api_client.post("/predict", json=payload)

        assert res.status_code == 200
        data = res.json()
        # Parse into Phase 1 schema to confirm response validity
        prediction = PredictionResult.model_validate(data)
        assert prediction.machine_id == sample_reading.machine_id
        assert 0.0 <= prediction.failure_probability <= 1.0
        assert prediction.risk_level is RiskLevel.LOW

    def test_predict_endpoint_invalid_payload_rejected(self, api_client, sample_reading):
        # Invalid temperature (process < air)
        bad_payload = sample_reading.model_dump(mode="json")
        bad_payload["air_temperature_k"] = 320.0
        bad_payload["process_temperature_k"] = 300.0

        res = api_client.post("/predict", json=bad_payload)
        assert res.status_code == 422  # Pydantic unprocessable entity

    def test_predict_batch_endpoint(self, api_client, sample_reading, high_risk_reading):
        batch_payload = [
            sample_reading.model_dump(mode="json"),
            high_risk_reading.model_dump(mode="json"),
        ]
        res = api_client.post("/predict/batch", json=batch_payload)

        assert res.status_code == 200
        data = res.json()
        assert len(data) == 2
        p1 = PredictionResult.model_validate(data[0])
        p2 = PredictionResult.model_validate(data[1])
        assert p1.machine_id == sample_reading.machine_id
        assert p2.machine_id == high_risk_reading.machine_id
