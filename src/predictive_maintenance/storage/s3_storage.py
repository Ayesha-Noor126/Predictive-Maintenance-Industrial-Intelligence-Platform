"""Amazon S3 data-lake storage adapter.

Uploads and manages raw and processed batch ingestion artifacts in an S3 bucket,
maintaining the defined data lake layout:

    s3://<bucket>/
    ├── raw/
    │   └── ai4i2020.csv
    └── processed/
        ├── validated/
        │   └── validated.jsonl
        ├── rejected/
        │   └── rejected.jsonl (if any)
        └── labels/
            └── labels.csv
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError

from predictive_maintenance.ingestion.batch_ingestion import BatchIngestionReport

logger = logging.getLogger(__name__)


class S3DataLakeStorage:
    """Manages data lake file uploads to an Amazon S3 bucket."""

    def __init__(self, bucket_name: str, s3_client: Any | None = None) -> None:
        self.bucket_name = bucket_name
        self.s3_client = s3_client or boto3.client("s3")

    def upload_file(self, local_path: str | Path, s3_key: str) -> str:
        """Upload a local file to a specific S3 object key.

        Returns the s3:// URI of the uploaded object.
        """
        local_path = Path(local_path)
        if not local_path.is_file():
            raise FileNotFoundError(f"File not found: {local_path}")

        try:
            logger.info("Uploading %s to s3://%s/%s", local_path, self.bucket_name, s3_key)
            self.s3_client.upload_file(str(local_path), self.bucket_name, s3_key)
            s3_uri = f"s3://{self.bucket_name}/{s3_key}"
            logger.info("Upload complete: %s", s3_uri)
            return s3_uri
        except ClientError as exc:
            logger.error("Failed to upload %s to s3://%s/%s: %s", local_path, self.bucket_name, s3_key, exc)
            raise

    def upload_batch_artifacts(
        self,
        report: BatchIngestionReport,
        raw_csv_path: str | Path | None = None,
    ) -> dict[str, str]:
        """Upload all batch ingestion outputs (and optionally raw CSV) to S3.

        Returns a dictionary mapping artifact type to s3:// URI.
        """
        uploaded: dict[str, str] = {}

        if raw_csv_path:
            raw_path = Path(raw_csv_path)
            s3_key = f"raw/{raw_path.name}"
            uploaded["raw"] = self.upload_file(raw_path, s3_key)

        if report.validated_path and report.validated_path.exists():
            s3_key = f"processed/validated/{report.validated_path.name}"
            uploaded["validated"] = self.upload_file(report.validated_path, s3_key)

        if report.rejected_path and report.rejected_path.exists():
            s3_key = f"processed/rejected/{report.rejected_path.name}"
            uploaded["rejected"] = self.upload_file(report.rejected_path, s3_key)

        if report.labels_path and report.labels_path.exists():
            s3_key = f"processed/labels/{report.labels_path.name}"
            uploaded["labels"] = self.upload_file(report.labels_path, s3_key)

        return uploaded

    def upload_features(
        self,
        features_path: str | Path,
        s3_key: str = "processed/features/features.parquet",
    ) -> str:
        """Upload engineered features Parquet file to S3."""
        return self.upload_file(features_path, s3_key)
