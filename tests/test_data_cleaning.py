"""Unit tests for data cleaning and data quality assessment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from predictive_maintenance.processing.data_cleaning import (
    assess_data_quality,
    clean_sensor_data,
)


@pytest.fixture
def sample_sensor_df():
    return pd.DataFrame(
        {
            "machine_type": ["L", "M", "H", "l"],
            "air_temperature_k": [298.1, 298.2, 298.4, 298.6],
            "process_temperature_k": [308.6, 308.7, 308.9, 309.1],
            "rotational_speed_rpm": [1551.0, 1408.0, 1782.0, 1423.0],
            "torque_nm": [42.8, 46.3, 23.9, 44.3],
            "tool_wear_min": [0.0, 3.0, 24.0, 29.0],
        }
    )


def test_assess_data_quality_clean(sample_sensor_df):
    report = assess_data_quality(sample_sensor_df)
    assert report.total_rows == 4
    assert report.is_clean is True
    assert report.temperature_inversion_count == 0
    assert len(report.missing_values_by_column) == 0


def test_assess_data_quality_with_nulls():
    df = pd.DataFrame(
        {
            "machine_type": ["L", None],
            "air_temperature_k": [298.1, np.nan],
            "process_temperature_k": [308.6, 308.7],
            "rotational_speed_rpm": [1551.0, 1408.0],
            "torque_nm": [42.8, 46.3],
            "tool_wear_min": [0.0, 3.0],
        }
    )
    report = assess_data_quality(df)
    assert report.is_clean is False
    assert "air_temperature_k" in report.missing_values_by_column
    assert "machine_type" in report.missing_values_by_column


def test_assess_data_quality_temp_inversion():
    df = pd.DataFrame(
        {
            "machine_type": ["L"],
            "air_temperature_k": [310.0],
            "process_temperature_k": [300.0],  # process < air
            "rotational_speed_rpm": [1500.0],
            "torque_nm": [40.0],
            "tool_wear_min": [10.0],
        }
    )
    report = assess_data_quality(df)
    assert report.is_clean is False
    assert report.temperature_inversion_count == 1


def test_clean_sensor_data_standardization(sample_sensor_df):
    cleaned = clean_sensor_data(sample_sensor_df)
    assert list(cleaned["machine_type"]) == ["L", "M", "H", "L"]
    assert cleaned["air_temperature_k"].dtype == np.float64


def test_clean_sensor_data_missing_column_raises():
    df = pd.DataFrame({"air_temperature_k": [300.0]})
    with pytest.raises(ValueError, match="missing required columns"):
        clean_sensor_data(df)


def test_clean_sensor_data_imputes_median():
    df = pd.DataFrame(
        {
            "machine_type": ["L", "M", "H"],
            "air_temperature_k": [300.0, np.nan, 302.0],
            "process_temperature_k": [310.0, 311.0, 312.0],
            "rotational_speed_rpm": [1500.0, 1550.0, 1600.0],
            "torque_nm": [40.0, 42.0, 44.0],
            "tool_wear_min": [0.0, 10.0, 20.0],
        }
    )
    cleaned = clean_sensor_data(df)
    assert not cleaned["air_temperature_k"].isna().any()
    assert cleaned.loc[1, "air_temperature_k"] == 301.0  # median of 300 and 302
