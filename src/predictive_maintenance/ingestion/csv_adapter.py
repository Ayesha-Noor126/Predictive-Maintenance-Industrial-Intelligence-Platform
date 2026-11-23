"""CSV adapter: converts AI4I 2020 CSV rows into the common SensorReading contract.

This module reads the raw AI4I CSV, maps its columns to ``SensorReading`` field
names, generates synthetic timestamps and machine IDs, and separates the target /
label columns so they never enter the sensor contract (target-leakage guard).

The returned list of dicts is ready to be passed to ``validate_batch()``.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Column mapping: AI4I CSV header  →  SensorReading field name
# ---------------------------------------------------------------------------
_COLUMN_MAP: dict[str, str] = {
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}

# Target / label columns that must NOT enter SensorReading.
LABEL_COLUMNS: list[str] = ["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]

# Key columns preserved alongside labels for traceability back to the raw CSV.
KEY_COLUMNS: list[str] = ["UDI", "Product ID"]

# Defaults for synthetic timestamp generation.
DEFAULT_BASE_TIMESTAMP: datetime = datetime(2024, 1, 1, tzinfo=timezone.utc)
DEFAULT_TIMESTAMP_INTERVAL: timedelta = timedelta(minutes=1)


def load_ai4i_csv(
    path: str | Path,
    *,
    base_timestamp: datetime = DEFAULT_BASE_TIMESTAMP,
    timestamp_interval: timedelta = DEFAULT_TIMESTAMP_INTERVAL,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Read the AI4I 2020 CSV and return sensor dicts + a labels DataFrame.

    Parameters
    ----------
    path
        Path to the ``ai4i2020.csv`` file.
    base_timestamp
        Start of the synthetic timestamp sequence (must be timezone-aware UTC).
    timestamp_interval
        Gap between consecutive synthetic timestamps.

    Returns
    -------
    sensor_records : list[dict]
        One dict per row, ready to be passed to ``validate_batch()``.
        Contains only operating-condition fields — no target columns.
    labels_df : pd.DataFrame
        Target columns (Machine failure, TWF, HDF, PWF, OSF, RNF) keyed
        by ``UDI`` and ``Product ID`` for traceability.
    """
    path = Path(path)
    df = pd.read_csv(path, encoding="utf-8-sig")
    logger.info("Loaded %d rows × %d columns from %s", len(df), len(df.columns), path.name)

    # --- Validate that all expected columns exist --------------------------
    required = set(LABEL_COLUMNS + KEY_COLUMNS + list(_COLUMN_MAP)) | {"Type"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing expected columns: {sorted(missing)}")

    # --- Extract labels (target columns + keys) ----------------------------
    labels_df = df[KEY_COLUMNS + LABEL_COLUMNS].copy()

    # --- Build sensor records as a DataFrame, then convert to dicts --------
    sensor_df = pd.DataFrame()
    sensor_df["machine_id"] = df["Product ID"].astype(str).str.strip()
    sensor_df["timestamp"] = [
        (base_timestamp + timestamp_interval * i).isoformat()
        for i in range(len(df))
    ]
    sensor_df["source"] = "ai4i_batch"
    sensor_df["machine_type"] = df["Type"].astype(str).str.strip()

    for csv_col, schema_field in _COLUMN_MAP.items():
        sensor_df[schema_field] = df[csv_col].astype(float)

    sensor_df["is_synthetic_metadata"] = True

    sensor_records: list[dict[str, Any]] = sensor_df.to_dict(orient="records")

    logger.info(
        "Adapted %d AI4I rows (synthetic timestamps from %s, interval %s)",
        len(sensor_records),
        base_timestamp.isoformat(),
        timestamp_interval,
    )
    return sensor_records, labels_df
