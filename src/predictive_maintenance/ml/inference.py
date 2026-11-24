"""SageMaker inference handler for predictive maintenance model."""

from __future__ import annotations

import json
import logging
import os

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FEATURE_NAMES = [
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

THRESHOLD = 0.7326985918334818


def model_fn(model_dir: str):
    """Load the ModelArtifact from model_dir."""
    model_path = os.path.join(model_dir, "approved_model.joblib")
    logger.info(f"Loading model from {model_path}")
    artifact = joblib.load(model_path)
    return artifact


def input_fn(request_body: str, content_type: str = "application/json"):
    """Deserialize request body into a pandas DataFrame."""
    if content_type != "application/json":
        raise ValueError(f"Unsupported content type: {content_type}")
    data = json.loads(request_body)
    # Accept either a single dict or a list of dicts
    if isinstance(data, dict):
        data = [data]
    df = pd.DataFrame(data)[FEATURE_NAMES]
    return df


def predict_fn(input_data: pd.DataFrame, artifact):
    """Run prediction using the loaded ModelArtifact."""
    model = artifact.model
    probs = model.predict_proba(input_data)
    failure_probs = probs[:, 1].tolist()
    predictions = [1 if p >= THRESHOLD else 0 for p in failure_probs]
    return {"probabilities": failure_probs, "predictions": predictions}


def output_fn(prediction: dict, accept: str = "application/json"):
    """Serialize prediction output to JSON."""
    return json.dumps(prediction), "application/json"
