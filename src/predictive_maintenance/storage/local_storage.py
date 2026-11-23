"""Local filesystem data-lake storage — mirrors the eventual S3 layout.

Writes ingestion outputs into a directory tree that maps 1-to-1 with the
planned S3 prefix structure so the same logical organisation works both
locally and in the cloud.

Layout::

    <base_dir>/
    └── processed/
        ├── validated/   # valid SensorReading records  (JSONL)
        ├── rejected/    # InvalidRecord payloads       (JSONL)
        └── labels/      # target columns for ML        (CSV)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from predictive_maintenance.schemas.sensor_schema import SensorReading
from predictive_maintenance.schemas.validation import InvalidRecord

logger = logging.getLogger(__name__)


class LocalDataLakeStorage:
    """Read / write helpers for the local data-lake directory tree."""

    def __init__(self, base_dir: str | Path) -> None:
        self._base = Path(base_dir)

    # -- writers ------------------------------------------------------------ #

    def write_validated(
        self,
        records: list[SensorReading],
        filename: str = "validated.jsonl",
    ) -> Path:
        """Write valid ``SensorReading`` objects as JSON Lines."""
        out_dir = self._base / "processed" / "validated"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename

        with out_path.open("w", encoding="utf-8") as fh:
            for record in records:
                fh.write(record.model_dump_json() + "\n")

        logger.info("Wrote %d validated records to %s", len(records), out_path)
        return out_path

    def write_rejected(
        self,
        records: list[InvalidRecord],
        filename: str = "rejected.jsonl",
    ) -> Path:
        """Write invalid records as JSON Lines for audit / reprocessing."""
        out_dir = self._base / "processed" / "rejected"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename

        with out_path.open("w", encoding="utf-8") as fh:
            for record in records:
                fh.write(json.dumps(record.to_dict(), default=str) + "\n")

        logger.info("Wrote %d rejected records to %s", len(records), out_path)
        return out_path

    def write_labels(
        self,
        labels_df: pd.DataFrame,
        filename: str = "labels.csv",
    ) -> Path:
        """Write target / label columns as CSV for model training (Phase 4)."""
        out_dir = self._base / "processed" / "labels"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename

        labels_df.to_csv(out_path, index=False)
        logger.info("Wrote labels (%d rows) to %s", len(labels_df), out_path)
        return out_path

    def write_features(
        self,
        features_df: pd.DataFrame,
        filename: str = "features.parquet",
    ) -> Path:
        """Write engineered features as an Apache Parquet file for model training (Phase 4)."""
        out_dir = self._base / "processed" / "features"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename

        features_df.to_parquet(out_path, index=False, engine="pyarrow")
        logger.info("Wrote features (%d rows × %d columns) to %s", len(features_df), len(features_df.columns), out_path)
        return out_path
