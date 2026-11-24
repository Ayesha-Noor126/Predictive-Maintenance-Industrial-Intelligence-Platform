"""SageMaker inference script for the Predictive Maintenance model.

This file is bundled into model.tar.gz alongside approved_model.joblib.
SageMaker's sklearn container calls these four functions automatically.

Bundle structure (model.tar.gz):
  model.joblib         — the trained ModelArtifact (Phase 4)
  inference.py         — this file
  code/                — (optional) additional helpers

Environment variables set by SageMaker at runtime:
  SAGEMAKER_PROGRAM    — 'inference.py' (set in create-model command)
  MODEL_PATH           — /opt/ml/model/model.joblib (set in create-model env)

Request format (JSON):
  {"instances": [[f1, f2, ..., f11], ...]}   # one row per instance
  Feature order must match FEATURE_COLUMNS from configs/model.yaml

Response format (JSON):
  {"predictions": [0.03, 0.87, ...]}   # failure probability per instance
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import joblib
import numpy as np

logger = logging.getLogger(__name__)

# Locked feature order — must match Phase 3 FEATURE_COLUMNS exactly
FEATURE_COLUMNS = [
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


def model_fn(model_dir: str) -> Any:
    """Load the ModelArtifact from the SageMaker model directory.

    SageMaker unpacks model.tar.gz into ``model_dir`` before calling this.
    """
    model_path = os.path.join(model_dir, "model.joblib")
    logger.info("Loading model from %s", model_path)
    artifact = joblib.load(model_path)
    logger.info(
        "Model loaded: %s v%s, threshold=%.4f",
        artifact.model_name,
        artifact.model_version,
        artifact.threshold,
    )
    return artifact


def input_fn(request_body: str, content_type: str = "application/json") -> np.ndarray:
    """Deserialize and validate the inference request.

    Expected input:
      {"instances": [[v1, v2, ..., v11], ...]}

    Returns
    -------
    np.ndarray of shape (n_samples, 11)
    """
    if content_type != "application/json":
        raise ValueError(f"Unsupported content type: {content_type}. Use application/json.")

    body = json.loads(request_body)
    instances = body.get("instances")
    if instances is None:
        raise ValueError("Request must have an 'instances' key with a list of feature rows.")

    arr = np.array(instances, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != len(FEATURE_COLUMNS):
        raise ValueError(
            f"Expected {len(FEATURE_COLUMNS)} features per instance, got {arr.shape[1]}. "
            f"Feature order: {FEATURE_COLUMNS}"
        )
    return arr


def predict_fn(input_data: np.ndarray, model: Any) -> np.ndarray:
    """Run model inference and return failure probabilities.

    Parameters
    ----------
    input_data:
        Feature matrix of shape (n_samples, 11) from input_fn.
    model:
        ModelArtifact loaded by model_fn.

    Returns
    -------
    np.ndarray of shape (n_samples,) with failure probabilities in [0, 1].
    """
    # model.model is the underlying sklearn/xgboost estimator
    probs = model.model.predict_proba(input_data)[:, 1]
    logger.info("Predicted %d instances; threshold=%.4f", len(probs), model.threshold)
    return probs


def output_fn(prediction: np.ndarray, accept: str = "application/json") -> tuple[str, str]:
    """Serialize predictions to JSON.

    Response format:
      {"predictions": [0.03, 0.87], "threshold": 0.7327}

    The threshold is included so the caller can apply binary classification
    without needing to know the model's internal configuration.
    """
    if accept not in ("application/json", "*/*"):
        raise ValueError(f"Unsupported accept type: {accept}. Use application/json.")

    response = {
        "predictions": prediction.tolist(),
        "feature_order": FEATURE_COLUMNS,
    }
    return json.dumps(response), "application/json"
