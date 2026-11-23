"""Tests for the AI4I CSV adapter."""

from __future__ import annotations

from pathlib import Path

import pytest

from predictive_maintenance.ingestion.csv_adapter import (
    KEY_COLUMNS,
    LABEL_COLUMNS,
    load_ai4i_csv,
)
from predictive_maintenance.schemas.validation import validate_batch

# Path to the real AI4I dataset (checked into data/raw/ during Phase 1 setup).
_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "ai4i2020.csv"


@pytest.fixture(scope="module")
def ai4i_data():
    """Load the AI4I dataset once per test module (10 k rows, ~0.3 s)."""
    return load_ai4i_csv(_CSV_PATH)


# ------------------------------------------------------------------ adapter #


class TestCsvAdapter:
    """Unit tests for ``load_ai4i_csv``."""

    def test_returns_correct_number_of_records(self, ai4i_data):
        records, labels = ai4i_data
        assert len(records) == 10_000
        assert len(labels) == 10_000

    def test_record_has_all_sensor_fields(self, ai4i_data):
        records, _ = ai4i_data
        expected = {
            "machine_id",
            "timestamp",
            "source",
            "machine_type",
            "air_temperature_k",
            "process_temperature_k",
            "rotational_speed_rpm",
            "torque_nm",
            "tool_wear_min",
            "is_synthetic_metadata",
        }
        assert set(records[0].keys()) == expected

    def test_source_is_ai4i_batch(self, ai4i_data):
        records, _ = ai4i_data
        assert all(r["source"] == "ai4i_batch" for r in records)

    def test_is_synthetic_metadata_true(self, ai4i_data):
        records, _ = ai4i_data
        assert all(r["is_synthetic_metadata"] is True for r in records)

    def test_machine_id_from_product_id(self, ai4i_data):
        records, _ = ai4i_data
        # First row of the AI4I CSV has Product ID "M14860"
        assert records[0]["machine_id"] == "M14860"

    def test_machine_type_mapping(self, ai4i_data):
        records, _ = ai4i_data
        assert records[0]["machine_type"] == "M"
        types_seen = {r["machine_type"] for r in records}
        assert types_seen == {"L", "M", "H"}

    def test_timestamps_are_deterministic_and_ordered(self, ai4i_data):
        records, _ = ai4i_data
        timestamps = [r["timestamp"] for r in records]
        assert timestamps == sorted(timestamps)
        # Every timestamp is unique
        assert len(set(timestamps)) == len(timestamps)

    def test_labels_contain_target_columns(self, ai4i_data):
        _, labels = ai4i_data
        for col in LABEL_COLUMNS:
            assert col in labels.columns
        for col in KEY_COLUMNS:
            assert col in labels.columns

    def test_no_target_columns_leak_into_sensor_records(self, ai4i_data):
        """Target columns must never appear in sensor dicts (leakage guard)."""
        records, _ = ai4i_data
        leakage_fields = {
            "machine_failure", "twf", "hdf", "pwf", "osf", "rnf",
            "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF",
            "UDI",
        }
        for record in records[:20]:  # spot-check first 20
            assert leakage_fields.isdisjoint(record.keys())

    def test_numeric_values_are_floats(self, ai4i_data):
        records, _ = ai4i_data
        for field in ("air_temperature_k", "process_temperature_k",
                      "rotational_speed_rpm", "torque_nm", "tool_wear_min"):
            assert isinstance(records[0][field], float)


# --------------------------------------------------- validation integration #


class TestAdapterValidationIntegration:
    """Confirm that adapted records pass the Phase 1 validation contract."""

    def test_all_records_pass_validation(self, ai4i_data):
        """Every AI4I row should produce a valid SensorReading."""
        records, _ = ai4i_data
        result = validate_batch(records)
        assert result.total == 10_000
        assert len(result.valid) == 10_000
        assert len(result.invalid) == 0
