"""SHAP feature explanations for predictions.

Computes feature contributions for individual predictions and transforms them
directly into the Phase 1 schema contract (``FeatureContribution``).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from predictive_maintenance.schemas.prediction_schema import FeatureContribution

logger = logging.getLogger(__name__)


class ShapExplainerWrapper:
    """Wrapper around SHAP to explain machine failure predictions."""

    def __init__(
        self,
        model: Any,
        feature_names: list[str],
        background_data: pd.DataFrame | np.ndarray | None = None,
    ) -> None:
        self.feature_names = feature_names
        self.raw_model = model

        # Handle Pipeline (e.g. Logistic Regression with StandardScaler) vs direct estimator
        if isinstance(model, Pipeline):
            estimator = model.named_steps.get("classifier", model[-1])
            scaler = model.named_steps.get("scaler", None)
            self._scaler = scaler
            self._estimator = estimator
            self._is_tree = False
        else:
            self._scaler = None
            self._estimator = model
            self._is_tree = hasattr(model, "feature_importances_")

        # Initialize SHAP explainer
        if self._is_tree:
            self._explainer = shap.TreeExplainer(self._estimator)
        else:
            # Use sample background data for linear/generic models
            bg = background_data if background_data is not None else np.zeros((1, len(feature_names)))
            if self._scaler is not None and isinstance(bg, (pd.DataFrame, np.ndarray)):
                bg = self._scaler.transform(bg)
            self._explainer = shap.LinearExplainer(self._estimator, bg)

    def explain_instance(
        self,
        features: dict[str, float] | pd.Series | np.ndarray,
        top_k: int = 5,
    ) -> list[FeatureContribution]:
        """Compute top-k SHAP feature contributions for a single observation.

        Parameters
        ----------
        features : dict, pd.Series, or np.ndarray
            Single record operating condition features.
        top_k : int, default 5
            Number of top contributing features to return.

        Returns
        -------
        list[FeatureContribution]
            List of Phase 1 ``FeatureContribution`` models sorted by absolute impact.
        """
        # Convert to numpy array with correct ordering
        if isinstance(features, dict):
            vals = np.array([[features[k] for k in self.feature_names]], dtype=np.float64)
        elif isinstance(features, pd.Series):
            vals = np.array([[features[k] for k in self.feature_names]], dtype=np.float64)
        elif isinstance(features, np.ndarray):
            vals = features.reshape(1, -1) if features.ndim == 1 else features
        else:
            raise TypeError(f"Unsupported features type: {type(features)}")

        # Scale if necessary
        model_input = self._scaler.transform(vals) if self._scaler is not None else vals

        # Compute SHAP values
        shap_values = self._explainer.shap_values(model_input)

        # Handle different SHAP output formats (list for multiclass/binary vs single array)
        if isinstance(shap_values, list):
            # Binary classification positive class SHAP values
            values = np.asarray(shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0])
        elif isinstance(shap_values, np.ndarray):
            if shap_values.ndim == 3:  # (samples, features, classes)
                values = shap_values[0, :, 1]
            elif shap_values.ndim == 2:  # (samples, features)
                values = shap_values[0]
            else:
                values = shap_values
        else:
            values = np.asarray(shap_values.values[0] if hasattr(shap_values, "values") else shap_values)

        # Build list of contributions sorted by absolute magnitude
        contributions: list[FeatureContribution] = []
        for feat_name, impact in zip(self.feature_names, values):
            contributions.append(
                FeatureContribution(feature=feat_name, contribution=float(impact))
            )

        # Sort descending by absolute contribution
        contributions.sort(key=lambda c: abs(c.contribution), reverse=True)
        return contributions[:top_k]
