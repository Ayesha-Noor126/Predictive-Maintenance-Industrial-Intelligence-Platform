"""Unit tests for S3 storage adapter using mocked boto3 client."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError

from predictive_maintenance.ingestion.batch_ingestion import BatchIngestionReport
from predictive_maintenance.storage.s3_storage import S3DataLakeStorage


@pytest.fixture
def mock_s3_client():
    return MagicMock()


@pytest.fixture
def s3_storage(mock_s3_client):
    return S3DataLakeStorage(bucket_name="test-bucket", s3_client=mock_s3_client)


def test_upload_file_success(s3_storage, mock_s3_client, tmp_path):
    test_file = tmp_path / "sample.txt"
    test_file.write_text("hello s3")

    uri = s3_storage.upload_file(test_file, "data/sample.txt")
    assert uri == "s3://test-bucket/data/sample.txt"
    mock_s3_client.upload_file.assert_called_once_with(str(test_file), "test-bucket", "data/sample.txt")


def test_upload_file_missing_raises(s3_storage):
    with pytest.raises(FileNotFoundError):
        s3_storage.upload_file(Path("/nonexistent/path/file.csv"), "raw/file.csv")


def test_upload_file_client_error(s3_storage, mock_s3_client, tmp_path):
    test_file = tmp_path / "sample.txt"
    test_file.write_text("test error")

    mock_s3_client.upload_file.side_effect = ClientError(
        {"Error": {"Code": "AccessDenied", "Message": "Access Denied"}},
        "UploadFile",
    )

    with pytest.raises(ClientError):
        s3_storage.upload_file(test_file, "test.txt")


def test_upload_batch_artifacts(s3_storage, mock_s3_client, tmp_path):
    raw_csv = tmp_path / "ai4i2020.csv"
    raw_csv.write_text("csv data")

    val_file = tmp_path / "validated.jsonl"
    val_file.write_text("{}\n")

    lbl_file = tmp_path / "labels.csv"
    lbl_file.write_text("UDI,Machine failure\n1,0\n")

    report = BatchIngestionReport(
        total_rows=1,
        valid_count=1,
        invalid_count=0,
        validated_path=val_file,
        rejected_path=None,
        labels_path=lbl_file,
    )

    uploaded = s3_storage.upload_batch_artifacts(report, raw_csv_path=raw_csv)

    assert "raw" in uploaded
    assert "validated" in uploaded
    assert "labels" in uploaded
    assert "rejected" not in uploaded
    assert mock_s3_client.upload_file.call_count == 3


def test_upload_features(s3_storage, mock_s3_client, tmp_path):
    feat_file = tmp_path / "features.parquet"
    feat_file.write_text("parquet-bytes")

    uri = s3_storage.upload_features(feat_file)
    assert uri == "s3://test-bucket/processed/features/features.parquet"
    mock_s3_client.upload_file.assert_called_once_with(
        str(feat_file), "test-bucket", "processed/features/features.parquet"
    )
