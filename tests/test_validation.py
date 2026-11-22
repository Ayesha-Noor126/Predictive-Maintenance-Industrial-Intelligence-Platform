"""Tests for the reusable validation layer (used by batch and Lambda)."""

import json

from predictive_maintenance.schemas.sensor_schema import SensorReading
from predictive_maintenance.schemas.validation import (
    InvalidRecord,
    validate_batch,
    validate_json,
    validate_record,
)
from tests.test_schemas import make_payload


def test_validate_record_valid():
    assert isinstance(validate_record(make_payload()), SensorReading)


def test_validate_record_invalid_reports_field_names():
    outcome = validate_record(make_payload(torque_nm=-3), index=7)
    assert isinstance(outcome, InvalidRecord)
    assert outcome.index == 7
    assert any(e.field == "torque_nm" for e in outcome.errors)
    assert outcome.raw["torque_nm"] == -3  # original payload preserved


def test_missing_value_is_reported_not_dropped():
    outcome = validate_record(make_payload(torque_nm=None))
    assert isinstance(outcome, InvalidRecord)


def test_validate_batch_separates_valid_and_invalid():
    records = [make_payload(), make_payload(machine_type="Z"), make_payload(tool_wear_min=50)]
    result = validate_batch(records)
    assert len(result.valid) == 2
    assert len(result.invalid) == 1
    assert result.total == 3  # nothing silently discarded
    assert result.invalid[0].index == 1


def test_validate_json_valid_bytes():
    outcome = validate_json(json.dumps(make_payload()).encode("utf-8"))
    assert isinstance(outcome, SensorReading)


def test_validate_json_malformed_does_not_raise():
    outcome = validate_json(b"{not json")
    assert isinstance(outcome, InvalidRecord)
    assert outcome.errors[0].error_type == "json_invalid"


def test_validate_json_non_object():
    outcome = validate_json("[1, 2, 3]")
    assert isinstance(outcome, InvalidRecord)
    assert outcome.errors[0].error_type == "not_object"


def test_validate_json_bad_utf8():
    assert isinstance(validate_json(b"\xff\xfe\x00"), InvalidRecord)


def test_batch_and_stream_use_identical_rules():
    """The same payload must get the same verdict via both entry points."""
    bad = make_payload(air_temperature_k=20.0)
    assert isinstance(validate_record(bad), InvalidRecord)
    assert isinstance(validate_json(json.dumps(bad)), InvalidRecord)
