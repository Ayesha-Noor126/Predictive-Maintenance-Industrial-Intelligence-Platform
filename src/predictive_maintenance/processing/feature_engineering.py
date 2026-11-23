"""Shared feature engineering module for batch and streaming pipelines.

Design rule:
    Both batch ML training/inference and real-time AWS Lambda stream processing
    must use this exact same transformation logic. Never duplicate feature
    transformations.

Features produced:
    1. Base operating conditions:
       - air_temperature_k
       - process_temperature_k
       - rotational_speed_rpm
       - torque_nm
       - tool_wear_min
    2. Physical / domain interactions:
       - temp_difference_k: (process_temperature_k - air_temperature_k)
         Relevant to Heat Dissipation Failure (HDF).
       - mechanical_power_w: (2 * pi / 60) * rotational_speed_rpm * torque_nm
         Rotational power output in Watts. Relevant to Power Failure (PWF).
       - overstrain_factor: tool_wear_min * torque_nm
         Product of wear and mechanical load. Relevant to Overstrain Failure (OSF).
    3. Categorical one-hot encoding for machine_type:
       - machine_type_H
       - machine_type_L
       - machine_type_M
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import pandas as pd

from predictive_maintenance.schemas.sensor_schema import SensorReading

# Fixed, deterministic list of feature names and ordering.
# This order is guaranteed across both batch DataFrames and single-record dicts.
FEATURE_COLUMNS: list[str] = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "temp_difference_k",
    "mechanical_power_w",
    "overstrain_factor",
    "machine_type_H",
    "machine_type_L",
    "machine_type_M",
]


def compute_features(reading: SensorReading | Mapping[str, Any]) -> dict[str, float]:
    """Compute features for a single sensor record (for streaming / Lambda).

    Parameters
    ----------
    reading : SensorReading or Mapping[str, Any]
        A validated sensor reading object or dict with sensor fields.

    Returns
    -------
    dict[str, float]
        Dictionary of feature names mapped to float values in the exact
        order defined by ``FEATURE_COLUMNS``.
    """
    if isinstance(reading, SensorReading):
        air_temp = float(reading.air_temperature_k)
        proc_temp = float(reading.process_temperature_k)
        speed = float(reading.rotational_speed_rpm)
        torque = float(reading.torque_nm)
        tool_wear = float(reading.tool_wear_min)
        m_type = str(reading.machine_type.value if hasattr(reading.machine_type, "value") else reading.machine_type).upper()
    else:
        air_temp = float(reading["air_temperature_k"])
        proc_temp = float(reading["process_temperature_k"])
        speed = float(reading["rotational_speed_rpm"])
        torque = float(reading["torque_nm"])
        tool_wear = float(reading["tool_wear_min"])
        raw_type = reading["machine_type"]
        m_type = str(raw_type.value if hasattr(raw_type, "value") else raw_type).upper()

    # Derived physical domain features
    temp_diff = proc_temp - air_temp
    # Power = Torque * angular_velocity = Torque * (2 * pi * RPM / 60)
    power_w = (2.0 * math.pi / 60.0) * speed * torque
    overstrain = tool_wear * torque

    # Categorical one-hot encoding for machine_type (L, M, H)
    type_h = 1.0 if m_type == "H" else 0.0
    type_l = 1.0 if m_type == "L" else 0.0
    type_m = 1.0 if m_type == "M" else 0.0

    features = {
        "air_temperature_k": air_temp,
        "process_temperature_k": proc_temp,
        "rotational_speed_rpm": speed,
        "torque_nm": torque,
        "tool_wear_min": tool_wear,
        "temp_difference_k": temp_diff,
        "mechanical_power_w": power_w,
        "overstrain_factor": overstrain,
        "machine_type_H": type_h,
        "machine_type_L": type_l,
        "machine_type_M": type_m,
    }

    # Ensure returned dict strictly follows FEATURE_COLUMNS order
    return {col: features[col] for col in FEATURE_COLUMNS}


def transform_features(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized feature transformation for a batch of sensor records (for batch / Glue).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing cleaned sensor reading columns:
        ``machine_type``, ``air_temperature_k``, ``process_temperature_k``,
        ``rotational_speed_rpm``, ``torque_nm``, ``tool_wear_min``.

    Returns
    -------
    pd.DataFrame
        DataFrame with exactly the columns defined by ``FEATURE_COLUMNS``,
        in that exact order, with float64 dtype.
    """
    result = pd.DataFrame(index=df.index)

    # Base operating conditions
    result["air_temperature_k"] = df["air_temperature_k"].astype(np.float64)
    result["process_temperature_k"] = df["process_temperature_k"].astype(np.float64)
    result["rotational_speed_rpm"] = df["rotational_speed_rpm"].astype(np.float64)
    result["torque_nm"] = df["torque_nm"].astype(np.float64)
    result["tool_wear_min"] = df["tool_wear_min"].astype(np.float64)

    # Domain features
    result["temp_difference_k"] = (result["process_temperature_k"] - result["air_temperature_k"]).astype(np.float64)
    result["mechanical_power_w"] = ((2.0 * math.pi / 60.0) * result["rotational_speed_rpm"] * result["torque_nm"]).astype(np.float64)
    result["overstrain_factor"] = (result["tool_wear_min"] * result["torque_nm"]).astype(np.float64)

    # Categorical one-hot encoding
    types = df["machine_type"].astype(str).str.strip().str.upper()
    result["machine_type_H"] = (types == "H").astype(np.float64)
    result["machine_type_L"] = (types == "L").astype(np.float64)
    result["machine_type_M"] = (types == "M").astype(np.float64)

    # Return with guaranteed columns and order
    return result[FEATURE_COLUMNS]
