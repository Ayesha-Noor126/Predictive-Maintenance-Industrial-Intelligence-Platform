"""Batch ingestion orchestrator for the AI4I 2020 dataset.

Coordinates the full local ingestion pipeline:  read CSV → adapt → validate →
write valid / rejected / labels into the local data-lake directory tree.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from predictive_maintenance.ingestion.csv_adapter import load_ai4i_csv
from predictive_maintenance.schemas.validation import BatchValidationResult, validate_batch
from predictive_maintenance.storage.local_storage import LocalDataLakeStorage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BatchIngestionReport:
    """Summary returned after a batch ingestion run."""

    total_rows: int
    valid_count: int
    invalid_count: int
    validated_path: Path
    rejected_path: Path | None
    labels_path: Path

    def __str__(self) -> str:
        return (
            f"Batch ingestion complete: {self.total_rows} rows — "
            f"{self.valid_count} valid, {self.invalid_count} invalid"
        )


def run_batch_ingestion(
    csv_path: str | Path,
    output_dir: str | Path,
) -> BatchIngestionReport:
    """Run the full batch ingestion pipeline.

    Parameters
    ----------
    csv_path
        Path to the ``ai4i2020.csv`` file.
    output_dir
        Root of the local data lake (e.g. the project's ``data/`` folder).

    Returns
    -------
    BatchIngestionReport
        Counts and paths of the written files.
    """
    csv_path = Path(csv_path)
    output_dir = Path(output_dir)

    # Step 1: Read and adapt
    logger.info("Step 1/3 — Reading and adapting CSV from %s", csv_path)
    sensor_records, labels_df = load_ai4i_csv(csv_path)

    # Step 2: Validate through the shared Pydantic contract
    logger.info("Step 2/3 — Validating %d records", len(sensor_records))
    result: BatchValidationResult = validate_batch(sensor_records)

    # Step 3: Persist to the local data lake
    logger.info("Step 3/3 — Writing outputs to %s", output_dir)
    storage = LocalDataLakeStorage(output_dir)
    validated_path = storage.write_validated(result.valid)
    rejected_path = storage.write_rejected(result.invalid) if result.invalid else None
    labels_path = storage.write_labels(labels_df)

    report = BatchIngestionReport(
        total_rows=result.total,
        valid_count=len(result.valid),
        invalid_count=len(result.invalid),
        validated_path=validated_path,
        rejected_path=rejected_path,
        labels_path=labels_path,
    )
    logger.info("%s", report)
    return report
