"""Integration tests for the batch ingestion pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from predictive_maintenance.ingestion.batch_ingestion import run_batch_ingestion

# Path to the real AI4I dataset.
_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "ai4i2020.csv"


@pytest.fixture(scope="module")
def ingestion_output(tmp_path_factory):
    """Run the full pipeline once per module and return the report."""
    out = tmp_path_factory.mktemp("datalake")
    return run_batch_ingestion(_CSV_PATH, out)


class TestBatchIngestion:
    """End-to-end tests for ``run_batch_ingestion``."""

    def test_all_records_valid(self, ingestion_output):
        report = ingestion_output
        assert report.total_rows == 10_000
        assert report.valid_count == 10_000
        assert report.invalid_count == 0

    def test_validated_file_exists_and_has_correct_line_count(self, ingestion_output):
        report = ingestion_output
        assert report.validated_path.exists()
        lines = report.validated_path.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 10_000

    def test_validated_records_are_valid_json(self, ingestion_output):
        report = ingestion_output
        with report.validated_path.open(encoding="utf-8") as fh:
            first = json.loads(fh.readline())
        assert "machine_id" in first
        assert first["source"] == "ai4i_batch"
        assert first["is_synthetic_metadata"] is True

    def test_no_rejected_file_when_all_valid(self, ingestion_output):
        report = ingestion_output
        assert report.rejected_path is None

    def test_labels_file_exists_and_has_correct_shape(self, ingestion_output):
        report = ingestion_output
        assert report.labels_path.exists()
        labels = pd.read_csv(report.labels_path)
        assert len(labels) == 10_000
        assert "Machine failure" in labels.columns
        assert "UDI" in labels.columns
        assert "Product ID" in labels.columns

    def test_data_lake_directory_structure(self, ingestion_output):
        """Directory tree must match the planned layout."""
        report = ingestion_output
        assert report.validated_path.parent.name == "validated"
        assert report.validated_path.parent.parent.name == "processed"
        assert report.labels_path.parent.name == "labels"
        assert report.labels_path.parent.parent.name == "processed"

    def test_validated_record_roundtrips_through_pydantic(self, ingestion_output):
        """A stored JSONL line must round-trip through SensorReading."""
        from predictive_maintenance.schemas.sensor_schema import SensorReading

        report = ingestion_output
        with report.validated_path.open(encoding="utf-8") as fh:
            line = fh.readline()
        restored = SensorReading.model_validate_json(line)
        assert restored.source.value == "ai4i_batch"
        assert restored.is_synthetic_metadata is True
