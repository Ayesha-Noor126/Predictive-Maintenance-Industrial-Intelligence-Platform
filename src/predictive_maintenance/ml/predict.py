"""Prediction and risk assessment engine."""

from __future__ import annotations

import logging
from typing import Any, Mapping

import numpy as np
import pandas as pd

from predictive_maintenance.ml.explain import ShapExplainerWrapper
from predictive_maintenance.ml.model_loader import ModelArtifact, load_model
from predictive_maintenance.schemas.prediction_schema import FeatureContribution, RiskLevel
from predictive_maintenance.schemas.sensor_schema import SensorReading

logger = logging.getLogger(__name__)


class Predictor:
    """Executes failure predictions, risk classification, and SHAP explanations."""

    def __init__(
        self,
        artifact: ModelArtifact,
        background_data: pd.DataFrame | np.ndarray | None = None,
        medium_risk_threshold: float = 0.30,
        high_risk_threshold: float = 0.60,
    ) -> None:
        self.artifact = artifact
        self.medium_risk_threshold = medium_risk_threshold
        self.high_risk_threshold = high_risk_threshold
        self.explainer = ShapExplainerWrapper(
            model=artifact.model,
            feature_names=artifact.feature_names,
            background_data=background_data,
        )

    @classmethod
    def from_path(cls, model_path: str, **kwargs) -> Predictor:
        artifact = load_model(model_path)
        return cls(artifact=artifact, **kwargs)

    def determine_risk_level(self, probability: float) -> RiskLevel:
        """Classify failure probability into Low, Medium, or High risk."""
        if probability >= self.high_risk_threshold:
            return RiskLevel.HIGH
        elif probability >= self.medium_risk_threshold:
            return RiskLevel.MEDIUM
        return RiskLevel.LOW

    def predict_features(
        self,
        features: dict[str, float] | pd.DataFrame,
        explain: bool = True,
    ) -> tuple[float, RiskLevel, list[FeatureContribution]]:
        """Run prediction on an engineered feature dictionary."""
        if isinstance(features, dict):
            X = pd.DataFrame([features])[self.artifact.feature_names]
        else:
            X = features[self.artifact.feature_names]

        # Get probability of failure
        probs = self.artifact.model.predict_proba(X)
        prob = float(probs[0, 1])
        risk_level = self.determine_risk_level(prob)

        contributions: list[FeatureContribution] = []
        if explain:
            contributions = self.explainer.explain_instance(X.iloc[0])

        return prob, risk_level, contributions
