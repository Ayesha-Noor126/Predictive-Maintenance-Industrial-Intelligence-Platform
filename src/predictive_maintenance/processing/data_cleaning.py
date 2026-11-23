"""Data cleaning and quality validation for sensor readings.

Provides functions to audit and clean tabular sensor readings prior to
feature engineering. Checks for missing values, duplicates, unexpected types,
and range violations.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# Expected operating condition columns and their expected dtypes
EXPECTED_COLUMNS: dict[str, str] = {
    "machine_type": "object",
    "air_temperature_k": "float64",
    "process_temperature_k": "float64",
    "rotational_speed_rpm": "float64",
    "torque_nm": "float64",
    "tool_wear_min": "float64",
}


@dataclass(frozen=True)
class DataQualityReport:
    """Summary of data quality checks performed on a batch of sensor data."""

    total_rows: int
    missing_values_by_column: dict[str, int] = field(default_factory=dict)
    duplicate_rows_count: int = 0
    temperature_inversion_count: int = 0
    is_clean: bool = True

    def __str__(self) -> str:
        status = "PASSED (Clean)" if self.is_clean else "WARNINGS FOUND"
        return (
            f"DataQualityReport [{status}]: {self.total_rows} total rows, "
            f"{self.duplicate_rows_count} duplicates, "
            f"{self.temperature_inversion_count} temp inversions, "
            f"{sum(self.missing_values_by_column.values())} total nulls"
        )


def assess_data_quality(df: pd.DataFrame) -> DataQualityReport:
    """Assess tabular sensor readings for quality issues.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing operating condition columns.

    Returns
    -------
    DataQualityReport
        Detailed quality report with counts of missing values, duplicates, etc.
    """
    total_rows = len(df)
    missing_by_col = {col: int(df[col].isna().sum()) for col in df.columns if df[col].isna().sum() > 0}

    # Duplicate check on core sensor readings
    cols_to_check = [c for c in EXPECTED_COLUMNS if c in df.columns]
    duplicate_count = int(df.duplicated(subset=cols_to_check).sum()) if cols_to_check else 0

    # Temperature physical consistency check: process temp >= air temp
    temp_inversion_count = 0
    if "process_temperature_k" in df.columns and "air_temperature_k" in df.columns:
        temp_inversion_count = int((df["process_temperature_k"] < df["air_temperature_k"]).sum())

    is_clean = (
        len(missing_by_col) == 0
        and temp_inversion_count == 0
    )

    report = DataQualityReport(
        total_rows=total_rows,
        missing_values_by_column=missing_by_col,
        duplicate_rows_count=duplicate_count,
        temperature_inversion_count=temp_inversion_count,
        is_clean=is_clean,
    )
    logger.info("%s", report)
    return report


def clean_sensor_data(df: pd.DataFrame, drop_duplicates: bool = False) -> pd.DataFrame:
    """Clean and standardize a DataFrame of sensor readings.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with validated or raw sensor columns.
    drop_duplicates : bool, default False
        Whether to drop duplicate sensor rows. For synthetic batch data like AI4I,
        duplicate feature rows may be legitimate repeated machine states.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with guaranteed column types and missing values handled.
    """
    cleaned = df.copy()

    # Ensure required columns are present
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in cleaned.columns]
    if missing_cols:
        raise ValueError(f"DataFrame is missing required columns: {missing_cols}")

    # Standardize machine_type to uppercase string
    cleaned["machine_type"] = cleaned["machine_type"].astype(str).str.strip().str.upper()

    # Convert numeric columns to float64
    for col in EXPECTED_COLUMNS:
        if col != "machine_type":
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").astype("float64")

    # Handle missing values if any exist (fill with median for continuous sensor signals)
    for col in EXPECTED_COLUMNS:
        if col != "machine_type" and cleaned[col].isna().any():
            median_val = cleaned[col].median()
            logger.warning("Imputing %d missing values in column '%s' with median %f", cleaned[col].isna().sum(), col, median_val)
            cleaned[col] = cleaned[col].fillna(median_val)

    if drop_duplicates:
        subset = list(EXPECTED_COLUMNS.keys())
        cleaned = cleaned.drop_duplicates(subset=subset).reset_index(drop=True)

    return cleaned
