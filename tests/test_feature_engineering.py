"""Tests for shared feature engineering — verifies streaming and batch parity."""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from predictive_maintenance.processing.feature_engineering import (
    FEATURE_COLUMNS,
    compute_features,
    transform_features,
)
from predictive_maintenance.schemas.sensor_schema import DataSource, MachineType, SensorReading


@pytest.fixture
def sample_reading():
    return SensorReading(
        machine_id="M14860",
        timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
        source=DataSource.AI4I_BATCH,
        machine_type=MachineType.MEDIUM,
        air_temperature_k=298.1,
        process_temperature_k=308.6,
        rotational_speed_rpm=1551.0,
        torque_nm=42.8,
        tool_wear_min=10.0,
        is_synthetic_metadata=True,
    )


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "machine_type": ["M", "L", "H"],
            "air_temperature_k": [298.1, 298.2, 298.4],
            "process_temperature_k": [308.6, 308.7, 308.9],
            "rotational_speed_rpm": [1551.0, 1408.0, 1782.0],
            "torque_nm": [42.8, 46.3, 23.9],
            "tool_wear_min": [10.0, 20.0, 30.0],
        }
    )


class TestSingleRecordFeatureEngineering:
    def test_compute_features_returns_all_columns(self, sample_reading):
        feats = compute_features(sample_reading)
        assert list(feats.keys()) == FEATURE_COLUMNS

    def test_compute_features_numeric_values(self, sample_reading):
        feats = compute_features(sample_reading)
        assert feats["air_temperature_k"] == 298.1
        assert feats["process_temperature_k"] == 308.6
        assert pytest.approx(feats["temp_difference_k"], rel=1e-4) == 10.5
        expected_power = (2.0 * math.pi / 60.0) * 1551.0 * 42.8
        assert pytest.approx(feats["mechanical_power_w"], rel=1e-4) == expected_power
        assert pytest.approx(feats["overstrain_factor"], rel=1e-4) == 10.0 * 42.8
        assert feats["machine_type_M"] == 1.0
        assert feats["machine_type_L"] == 0.0
        assert feats["machine_type_H"] == 0.0

    def test_compute_features_from_dict(self):
        raw = {
            "machine_type": "L",
            "air_temperature_k": 300.0,
            "process_temperature_k": 310.0,
            "rotational_speed_rpm": 1500.0,
            "torque_nm": 40.0,
            "tool_wear_min": 50.0,
        }
        feats = compute_features(raw)
        assert feats["machine_type_L"] == 1.0
        assert feats["machine_type_M"] == 0.0
        assert feats["machine_type_H"] == 0.0
        assert pytest.approx(feats["temp_difference_k"]) == 10.0


class TestBatchFeatureEngineering:
    def test_transform_features_returns_correct_shape(self, sample_df):
        features_df = transform_features(sample_df)
        assert list(features_df.columns) == FEATURE_COLUMNS
        assert len(features_df) == 3
        assert features_df.dtypes["air_temperature_k"] == np.float64

    def test_categorical_one_hot_encoding(self, sample_df):
        features_df = transform_features(sample_df)
        assert list(features_df["machine_type_M"]) == [1.0, 0.0, 0.0]
        assert list(features_df["machine_type_L"]) == [0.0, 1.0, 0.0]
        assert list(features_df["machine_type_H"]) == [0.0, 0.0, 1.0]


class TestBatchStreamingParity:
    """CRITICAL TEST: Ensures batch and streaming compute the exact same values."""

    def test_single_and_batch_yield_identical_results(self, sample_reading):
        single_feats = compute_features(sample_reading)

        df_row = pd.DataFrame(
            [
                {
                    "machine_type": sample_reading.machine_type.value,
                    "air_temperature_k": sample_reading.air_temperature_k,
                    "process_temperature_k": sample_reading.process_temperature_k,
                    "rotational_speed_rpm": sample_reading.rotational_speed_rpm,
                    "torque_nm": sample_reading.torque_nm,
                    "tool_wear_min": sample_reading.tool_wear_min,
                }
            ]
        )
        batch_feats = transform_features(df_row).iloc[0].to_dict()

        for col in FEATURE_COLUMNS:
            assert pytest.approx(single_feats[col], rel=1e-6) == batch_feats[col], f"Mismatch on feature: {col}"
