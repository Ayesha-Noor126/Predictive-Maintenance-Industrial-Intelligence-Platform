"""Tests for the common sensor and prediction contracts."""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from predictive_maintenance.schemas.prediction_schema import (
    FailureMode,
    FeatureContribution,
    PredictionResult,
    Recommendation,
    RiskLevel,
)
from predictive_maintenance.schemas.sensor_schema import DataSource, MachineType, SensorReading


def make_payload(**overrides):
    payload = {
        "machine_id": "MACHINE_001",
        "timestamp": "2026-11-20T10:00:00Z",
        "source": "simulated_stream",
        "machine_type": "M",
        "air_temperature_k": 300.1,
        "process_temperature_k": 310.2,
        "rotational_speed_rpm": 1500,
        "torque_nm": 40.0,
        "tool_wear_min": 100,
    }
    payload.update(overrides)
    return payload


def test_valid_reading_parses():
    reading = SensorReading.model_validate(make_payload())
    assert reading.machine_type is MachineType.MEDIUM
    assert reading.source is DataSource.SIMULATED_STREAM
    assert reading.timestamp_utc().tzinfo == timezone.utc
    assert reading.is_synthetic_metadata is False


def test_naive_timestamp_rejected():
    with pytest.raises(ValidationError):
        SensorReading.model_validate(make_payload(timestamp="2026-11-20T10:00:00"))


@pytest.mark.parametrize(
    "field,value",
    [
        ("air_temperature_k", 27.0),  # Celsius sent instead of Kelvin
        ("rotational_speed_rpm", -5),
        ("torque_nm", 9999),
        ("tool_wear_min", -1),
        ("air_temperature_k", float("nan")),
        ("torque_nm", float("inf")),
    ],
)
def test_out_of_range_or_non_finite_rejected(field, value):
    with pytest.raises(ValidationError):
        SensorReading.model_validate(make_payload(**{field: value}))


def test_invalid_machine_type_rejected():
    with pytest.raises(ValidationError):
        SensorReading.model_validate(make_payload(machine_type="X"))


def test_missing_required_field_rejected():
    payload = make_payload()
    del payload["torque_nm"]
    with pytest.raises(ValidationError):
        SensorReading.model_validate(payload)


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        SensorReading.model_validate(make_payload(machine_failure=1))  # leakage guard


def test_process_temp_below_air_temp_rejected():
    with pytest.raises(ValidationError):
        SensorReading.model_validate(make_payload(air_temperature_k=305.0, process_temperature_k=300.0))


def test_bad_machine_id_rejected():
    with pytest.raises(ValidationError):
        SensorReading.model_validate(make_payload(machine_id="bad id!"))


def test_reading_is_immutable():
    reading = SensorReading.model_validate(make_payload())
    with pytest.raises(ValidationError):
        reading.torque_nm = 1.0


def test_prediction_result_roundtrip_json():
    result = PredictionResult(
        machine_id="MACHINE_001",
        timestamp=datetime(2026, 11, 20, 10, 0, tzinfo=timezone.utc),
        source=DataSource.SIMULATED_STREAM,
        failure_probability=0.5,  # test value only, not a model result
        risk_level=RiskLevel.MEDIUM,
        possible_failure_modes=[FailureMode.TWF, FailureMode.OSF],
        top_contributing_features=[FeatureContribution(feature="tool_wear_min", contribution=0.2)],
        recommendation=Recommendation(rule_based_actions=["Inspect tool"]),
    )
    restored = PredictionResult.model_validate_json(result.model_dump_json())
    assert restored == result
    assert restored.recommendation.llm_explanation is None


@pytest.mark.parametrize("probability", [-0.1, 1.1])
def test_prediction_probability_bounds(probability):
    with pytest.raises(ValidationError):
        PredictionResult(
            machine_id="M1",
            timestamp=datetime(2026, 11, 20, tzinfo=timezone.utc),
            source=DataSource.AI4I_BATCH,
            failure_probability=probability,
            risk_level=RiskLevel.LOW,
        )
