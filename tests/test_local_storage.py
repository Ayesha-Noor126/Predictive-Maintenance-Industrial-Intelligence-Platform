"""Tests for the local data-lake storage writer."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd
import pytest

from predictive_maintenance.schemas.sensor_schema import DataSource, MachineType, SensorReading
from predictive_maintenance.schemas.validation import FieldError, InvalidRecord
from predictive_maintenance.storage.local_storage import LocalDataLakeStorage


def _make_reading(**overrides) -> SensorReading:
    defaults = {
        "machine_id": "TEST_001",
        "timestamp": datetime(2024, 1, 1, tzinfo=timezone.utc),
        "source": DataSource.AI4I_BATCH,
        "machine_type": MachineType.MEDIUM,
        "air_temperature_k": 300.0,
        "process_temperature_k": 310.0,
        "rotational_speed_rpm": 1500.0,
        "torque_nm": 40.0,
        "tool_wear_min": 100.0,
        "is_synthetic_metadata": True,
    }
    defaults.update(overrides)
    return SensorReading.model_validate(defaults)


class TestWriteValidated:
    def test_creates_jsonl_file(self, tmp_path):
        storage = LocalDataLakeStorage(tmp_path)
        records = [_make_reading(machine_id=f"M{i}") for i in range(3)]
        path = storage.write_validated(records)

        assert path.exists()
        lines = path.read_text().strip().split("\n")
        assert len(lines) == 3

    def test_each_line_is_valid_json(self, tmp_path):
        storage = LocalDataLakeStorage(tmp_path)
        path = storage.write_validated([_make_reading()])

        with path.open() as fh:
            obj = json.loads(fh.readline())
        assert obj["machine_id"] == "TEST_001"

    def test_directory_structure(self, tmp_path):
        storage = LocalDataLakeStorage(tmp_path)
        path = storage.write_validated([_make_reading()])

        assert path.parent.name == "validated"
        assert path.parent.parent.name == "processed"


class TestWriteRejected:
    def test_creates_jsonl_file(self, tmp_path):
        storage = LocalDataLakeStorage(tmp_path)
        invalid = InvalidRecord(
            raw={"machine_id": "X"},
            errors=[FieldError(field="torque_nm", message="missing", error_type="missing")],
            index=0,
        )
        path = storage.write_rejected([invalid])

        assert path.exists()
        with path.open() as fh:
            obj = json.loads(fh.readline())
        assert obj["index"] == 0
        assert obj["raw"]["machine_id"] == "X"
        assert obj["errors"][0]["field"] == "torque_nm"


class TestWriteLabels:
    def test_creates_csv_file(self, tmp_path):
        storage = LocalDataLakeStorage(tmp_path)
        df = pd.DataFrame({"UDI": [1, 2], "Machine failure": [0, 1]})
        path = storage.write_labels(df)

        assert path.exists()
        loaded = pd.read_csv(path)
        assert len(loaded) == 2
        assert list(loaded.columns) == ["UDI", "Machine failure"]


class TestWriteFeatures:
    def test_creates_parquet_file(self, tmp_path):
        storage = LocalDataLakeStorage(tmp_path)
        df = pd.DataFrame({"air_temperature_k": [298.1, 298.2], "temp_difference_k": [10.5, 10.5]})
        path = storage.write_features(df)

        assert path.exists()
        assert path.suffix == ".parquet"
        loaded = pd.read_parquet(path)
        assert len(loaded) == 2
        assert list(loaded.columns) == ["air_temperature_k", "temp_difference_k"]
