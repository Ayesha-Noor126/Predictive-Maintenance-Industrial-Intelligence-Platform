"""AWS Lambda inference handler for Predictive Maintenance Platform.

Replaces the SageMaker real-time endpoint with a serverless Lambda Function
and Function URL.

Supports both:
  1. Direct Lambda Function URL (HTTP POST payload in event['body'])
  2. Direct Boto3 Lambda invocation (direct dict or string in event)
"""

from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger()
logger.setLevel(logging.INFO)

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

# Global model cache across warm Lambda invocations
_model_artifact = None


def get_model():
    """Load and cache the ModelArtifact in memory."""
    global _model_artifact
    if _model_artifact is None:
        model_path = os.environ.get("MODEL_PATH", "approved_model.joblib")
        if not os.path.exists(model_path):
            # Check local models dir fallback
            alt_path = Path(__file__).resolve().parent.parent.parent / "models" / "approved_model.joblib"
            if alt_path.exists():
                model_path = str(alt_path)

        logger.info("Loading model artifact from %s", model_path)
        _model_artifact = joblib.load(model_path)
        logger.info(
            "Model loaded: %s v%s, threshold=%.4f",
            getattr(_model_artifact, "model_name", "RandomForest"),
            getattr(_model_artifact, "model_version", "1.0.0"),
            getattr(_model_artifact, "threshold", THRESHOLD),
        )
    return _model_artifact


def parse_input(raw_data: Any) -> pd.DataFrame:
    """Parse raw payload into ordered feature DataFrame."""
    if isinstance(raw_data, str):
        data = json.loads(raw_data)
    else:
        data = raw_data

    # Support format: {"instances": [[f1, f2, ...], ...]}
    if isinstance(data, dict):
        if "instances" in data:
            instances = data["instances"]
            if instances and isinstance(instances[0], list):
                return pd.DataFrame(instances, columns=FEATURE_NAMES)
            elif instances and isinstance(instances[0], dict):
                return pd.DataFrame(instances)[FEATURE_NAMES]
            else:
                data = [instances]
        else:
            data = [data]

    # Support list of dicts or list of lists
    if isinstance(data, list):
        if data and isinstance(data[0], list):
            return pd.DataFrame(data, columns=FEATURE_NAMES)
        return pd.DataFrame(data)[FEATURE_NAMES]

    raise ValueError(f"Unrecognized payload structure: {type(data)}")


def run_prediction(df: pd.DataFrame, artifact: Any) -> dict[str, Any]:
    """Execute model inference and return standardized predictions."""
    model = getattr(artifact, "model", artifact)
    probs = model.predict_proba(df)[:, 1]
    prob_list = [float(p) for p in probs]
    pred_list = [1 if p >= THRESHOLD else 0 for p in prob_list]

    return {
        "predictions": prob_list,
        "class_predictions": pred_list,
        "threshold": THRESHOLD,
        "feature_order": FEATURE_NAMES,
    }


def lambda_handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """AWS Lambda entry point for Function URL and SDK invocations."""
    try:
        raw_body = event.get("body", event)
        if event.get("isBase64Encoded", False) and isinstance(raw_body, str):
            raw_body = base64.b64decode(raw_body).decode("utf-8")

        # Parse features and predict
        df = parse_input(raw_body)
        artifact = get_model()
        result = run_prediction(df, artifact)

        # Return standardized HTTP response for Function URL
        return {
            "statusCode": 200,
            "headers": {
                "Content-Type": "application/json",
                "Access-Control-Allow-Origin": "*",
            },
            "body": json.dumps(result),
        }

    except Exception as exc:
        logger.error("Inference failure: %s", exc, exc_info=True)
        return {
            "statusCode": 400,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": str(exc)}),
        }
