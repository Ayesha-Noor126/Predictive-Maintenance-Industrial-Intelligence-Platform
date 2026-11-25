"""Unified Prediction Service interface.

Provides a single standardized prediction engine for batch pipelines,
real-time streaming (Lambda), and FastAPI prediction endpoints.

Converts validated ``SensorReading`` records into engineered features,
runs model inference through configurable backends (Local Joblib or AWS SageMaker),
assigns risk classifications, extracts SHAP explanations, identifies potential
failure modes, and returns the common ``PredictionResult`` contract.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from predictive_maintenance.processing.feature_engineering import compute_features, transform_features
from predictive_maintenance.schemas.prediction_schema import (
    FailureMode,
    FeatureContribution,
    PredictionResult,
    RiskLevel,
)
from predictive_maintenance.schemas.sensor_schema import SensorReading
from predictive_maintenance.schemas.validation import validate_record

logger = logging.getLogger(__name__)


class PredictionBackend(ABC):
    """Abstract inference backend (supports Local artifact and SageMaker endpoint)."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Name of the model."""

    @property
    @abstractmethod
    def model_version(self) -> str:
        """Version string of the model."""

    @property
    @abstractmethod
    def threshold(self) -> float:
        """Calibrated decision threshold."""

    @property
    @abstractmethod
    def feature_names(self) -> list[str]:
        """Ordered list of required feature names."""

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Compute failure probability for feature matrix."""

    @abstractmethod
    def explain_instance(self, features: dict[str, float] | pd.Series, top_k: int = 5) -> list[FeatureContribution]:
        """Generate SHAP feature contributions."""


class LocalModelBackend(PredictionBackend):
    """Local model backend loading Joblib model artifact."""

    def __init__(self, model_path: str | Path) -> None:
        from predictive_maintenance.ml.explain import ShapExplainerWrapper
        from predictive_maintenance.ml.model_loader import ModelArtifact, load_model

        self.artifact: ModelArtifact = load_model(model_path)
        self.explainer = ShapExplainerWrapper(
            model=self.artifact.model,
            feature_names=self.artifact.feature_names,
        )

    @property
    def model_name(self) -> str:
        return self.artifact.model_name

    @property
    def model_version(self) -> str:
        return self.artifact.model_version

    @property
    def threshold(self) -> float:
        return self.artifact.threshold

    @property
    def feature_names(self) -> list[str]:
        return self.artifact.feature_names

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_ordered = X[self.feature_names]
        probs = self.artifact.model.predict_proba(X_ordered)
        return probs[:, 1]

    def explain_instance(self, features: dict[str, float] | pd.Series, top_k: int = 5) -> list[FeatureContribution]:
        return self.explainer.explain_instance(features, top_k=top_k)


class LambdaUrlBackend(PredictionBackend):
    """Remote inference backend invoking AWS Lambda Function URL."""

    def __init__(
        self,
        function_url: str,
        model_name: str = "RandomForest",
        model_version: str = "1.0.0",
        threshold: float = 0.7326985918334818,
    ) -> None:
        self.function_url = function_url.rstrip("/")
        self._model_name = model_name
        self._model_version = model_version
        self._threshold = threshold
        self._feature_names = [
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

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def feature_names(self) -> list[str]:
        return self._feature_names

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        import httpx

        X_ordered = X[self.feature_names]
        payload = {"instances": X_ordered.values.tolist()}
        response = httpx.post(
            self.function_url,
            json=payload,
            timeout=30.0,
            headers={"Content-Type": "application/json"},
        )
        response.raise_for_status()
        data = response.json()
        return np.array(data.get("predictions", []), dtype=np.float64)

    def explain_instance(self, features: dict[str, float] | pd.Series, top_k: int = 5) -> list[FeatureContribution]:
        return []


def identify_possible_failure_modes(
    reading: SensorReading | Mapping[str, Any],
    features: dict[str, float],
    probability: float,
) -> list[FailureMode]:
    """Diagnose physical failure patterns based on domain operating limits.

    Failure modes from AI4I:
      - TWF (Tool Wear Failure): tool wear min reaches replacement limit (~200 min)
      - HDF (Heat Dissipation Failure): process temp - air temp < 8.6 K & speed < 1380 rpm
      - PWF (Power Failure): power < 3500 W or > 9000 W
      - OSF (Overstrain Failure): tool wear * torque exceeds threshold (> 11000)
      - RNF (Random Failure): anomalous failure with normal operating conditions
    """
    modes: list[FailureMode] = []
    if probability < 0.20:
        return modes  # Do not assign failure modes if probability is negligible

    if isinstance(reading, SensorReading):
        tool_wear = float(reading.tool_wear_min)
        speed = float(reading.rotational_speed_rpm)
    else:
        tool_wear = float(reading.get("tool_wear_min", 0))
        speed = float(reading.get("rotational_speed_rpm", 0))

    temp_diff = features.get("temp_difference_k", 0.0)
    power = features.get("mechanical_power_w", 0.0)
    overstrain = features.get("overstrain_factor", 0.0)

    if tool_wear >= 200.0:
        modes.append(FailureMode.TWF)
    if temp_diff < 8.6 and speed < 1380.0:
        modes.append(FailureMode.HDF)
    if power < 3500.0 or power > 9000.0:
        modes.append(FailureMode.PWF)
    if overstrain > 11000.0:
        modes.append(FailureMode.OSF)

    # If failure probability is high but no deterministic failure mode is triggered
    if probability >= 0.50 and not modes:
        modes.append(FailureMode.RNF)

    return modes


class PredictionService:
    """Unified service for single-event and batch predictions."""

    def __init__(
        self,
        backend: PredictionBackend,
        medium_risk_threshold: float = 0.30,
        high_risk_threshold: float = 0.60,
    ) -> None:
        self.backend = backend
        self.medium_risk_threshold = medium_risk_threshold
        self.high_risk_threshold = high_risk_threshold

    @classmethod
    def from_local_model(cls, model_path: str | Path, **kwargs) -> PredictionService:
        backend = LocalModelBackend(model_path)
        return cls(backend=backend, **kwargs)

    @classmethod
    def from_lambda_url(cls, function_url: str, **kwargs) -> PredictionService:
        backend = LambdaUrlBackend(function_url=function_url)
        return cls(backend=backend, **kwargs)

    def determine_risk_level(self, probability: float) -> RiskLevel:
        """Classify failure risk."""
        if probability >= self.high_risk_threshold:
            return RiskLevel.HIGH
        elif probability >= self.medium_risk_threshold:
            return RiskLevel.MEDIUM
        return RiskLevel.LOW

    def predict_reading(
        self,
        reading: SensorReading | Mapping[str, Any],
        explain: bool = True,
        top_k: int = 5,
    ) -> PredictionResult:
        """Predict failure probability and risk for a single sensor reading.

        Parameters
        ----------
        reading : SensorReading or Mapping[str, Any]
            Validated reading or dict payload.
        explain : bool, default True
            Whether to compute SHAP feature contributions.
        top_k : int, default 5
            Number of top SHAP explanations.

        Returns
        -------
        PredictionResult
            Conforms strictly to the Phase 1 schema.
        """
        # Validate into SensorReading if raw dict passed
        if not isinstance(reading, SensorReading):
            validated = validate_record(reading)
            if not isinstance(validated, SensorReading):
                raise ValueError(f"Input failed sensor validation: {validated.errors}")
            reading = validated

        # 1. Feature transformation (reusing Phase 3)
        features = compute_features(reading)

        # 2. Model inference
        X = pd.DataFrame([features])[self.backend.feature_names]
        prob = float(self.backend.predict_proba(X)[0])
        risk_level = self.determine_risk_level(prob)

        # 3. SHAP explanations
        contributions: list[FeatureContribution] = []
        if explain:
            contributions = self.backend.explain_instance(features, top_k=top_k)

        # 4. Failure mode diagnostics
        failure_modes = identify_possible_failure_modes(reading, features, prob)

        # 5. Build PredictionResult (Phase 1 contract)
        return PredictionResult(
            machine_id=reading.machine_id,
            timestamp=reading.timestamp,
            source=reading.source,
            failure_probability=prob,
            risk_level=risk_level,
            model_version=self.backend.model_version,
            possible_failure_modes=failure_modes,
            top_contributing_features=contributions,
            is_synthetic_metadata=reading.is_synthetic_metadata,
        )

    def predict_batch(
        self,
        readings: list[SensorReading | Mapping[str, Any]],
        explain: bool = False,
    ) -> list[PredictionResult]:
        """Perform vectorized batch inference across a collection of readings."""
        if not readings:
            return []

        # Validate all items
        validated_readings: list[SensorReading] = []
        for r in readings:
            if isinstance(r, SensorReading):
                validated_readings.append(r)
            else:
                val = validate_record(r)
                if not isinstance(val, SensorReading):
                    raise ValueError(f"Batch item failed validation: {val.errors}")
                validated_readings.append(val)

        # Vectorized feature transformation
        df_raw = pd.DataFrame(
            [
                {
                    "machine_type": r.machine_type.value,
                    "air_temperature_k": r.air_temperature_k,
                    "process_temperature_k": r.process_temperature_k,
                    "rotational_speed_rpm": r.rotational_speed_rpm,
                    "torque_nm": r.torque_nm,
                    "tool_wear_min": r.tool_wear_min,
                }
                for r in validated_readings
            ]
        )
        features_df = transform_features(df_raw)

        # Vectorized probability prediction
        probs = self.backend.predict_proba(features_df)

        results: list[PredictionResult] = []
        for i, reading in enumerate(validated_readings):
            prob = float(probs[i])
            risk = self.determine_risk_level(prob)
            feat_dict = features_df.iloc[i].to_dict()
            modes = identify_possible_failure_modes(reading, feat_dict, prob)
            contribs: list[FeatureContribution] = []
            if explain:
                contribs = self.backend.explain_instance(feat_dict)

            results.append(
                PredictionResult(
                    machine_id=reading.machine_id,
                    timestamp=reading.timestamp,
                    source=reading.source,
                    failure_probability=prob,
                    risk_level=risk,
                    model_version=self.backend.model_version,
                    possible_failure_modes=modes,
                    top_contributing_features=contribs,
                    is_synthetic_metadata=reading.is_synthetic_metadata,
                )
            )

        return results
