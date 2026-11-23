"""Unit tests for Phase 4 ML training, evaluation, threshold tuning, and SHAP."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from predictive_maintenance.ml.evaluate import (
    compare_models,
    evaluate_model,
    tune_threshold,
)
from predictive_maintenance.ml.explain import ShapExplainerWrapper
from predictive_maintenance.ml.model_loader import (
    ModelArtifact,
    ModelMetadata,
    load_model,
    save_model,
)
from predictive_maintenance.ml.predict import Predictor
from predictive_maintenance.ml.train import (
    split_data,
    train_logistic_regression,
    train_random_forest,
    train_xgboost,
)
from predictive_maintenance.schemas.prediction_schema import FeatureContribution, RiskLevel


@pytest.fixture
def synthetic_classification_data():
    np.random.seed(42)
    n = 200
    # Create 11 feature columns matching Phase 3
    cols = [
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
    data = np.random.randn(n, len(cols))
    df = pd.DataFrame(data, columns=cols)
    # 5% positive class
    y = pd.Series((df["overstrain_factor"] > 1.2).astype(int), name="Machine failure")
    return df, y


class TestTrainAndSplit:
    def test_stratified_split(self, synthetic_classification_data):
        X, y = synthetic_classification_data
        splits = split_data(X, y, val_size=0.15, test_size=0.15, random_state=42)

        assert len(splits.X_train) + len(splits.X_val) + len(splits.X_test) == len(X)
        assert splits.feature_names == list(X.columns)

    def test_train_models(self, synthetic_classification_data):
        X, y = synthetic_classification_data
        lr = train_logistic_regression(X, y)
        rf = train_random_forest(X, y, n_estimators=10)
        xgb = train_xgboost(X, y, n_estimators=10)

        assert hasattr(lr, "predict_proba")
        assert hasattr(rf, "predict_proba")
        assert hasattr(xgb, "predict_proba")


class TestEvaluationAndTuning:
    def test_evaluate_model_metrics(self, synthetic_classification_data):
        X, y = synthetic_classification_data
        rf = train_random_forest(X, y, n_estimators=10)
        metrics = evaluate_model(rf, X, y, model_name="RandomForest", threshold=0.5)

        assert 0.0 <= metrics.accuracy <= 1.0
        assert 0.0 <= metrics.f1 <= 1.0
        assert 0.0 <= metrics.pr_auc <= 1.0

    def test_tune_threshold(self, synthetic_classification_data):
        X, y = synthetic_classification_data
        rf = train_random_forest(X, y, n_estimators=10)
        threshold, score = tune_threshold(rf, X, y)

        assert 0.0 <= threshold <= 1.0
        assert 0.0 <= score <= 1.0

    def test_compare_models(self, synthetic_classification_data):
        X, y = synthetic_classification_data
        models = {
            "LR": train_logistic_regression(X, y),
            "RF": train_random_forest(X, y, n_estimators=10),
        }
        df_comp = compare_models(models, X, y)
        assert len(df_comp) == 2
        assert "pr_auc" in df_comp.columns
        assert "f1" in df_comp.columns


class TestShapExplainer:
    def test_shap_explanation_structure(self, synthetic_classification_data):
        X, y = synthetic_classification_data
        rf = train_random_forest(X, y, n_estimators=10)
        explainer = ShapExplainerWrapper(rf, list(X.columns))

        contributions = explainer.explain_instance(X.iloc[0], top_k=3)
        assert len(contributions) == 3
        assert isinstance(contributions[0], FeatureContribution)
        assert isinstance(contributions[0].feature, str)
        assert isinstance(contributions[0].contribution, float)


class TestModelPersistenceAndPredict:
    def test_save_and_load_artifact(self, synthetic_classification_data, tmp_path):
        X, y = synthetic_classification_data
        rf = train_random_forest(X, y, n_estimators=10)
        metadata = ModelMetadata(
            model_name="RandomForest",
            model_version="1.0.0",
            created_at="2026-11-23T00:00:00Z",
            feature_names=list(X.columns),
            threshold=0.45,
            metrics={"f1": 0.85},
        )
        artifact = ModelArtifact(model=rf, metadata=metadata)

        model_path = save_model(artifact, tmp_path)
        assert model_path.exists()

        loaded = load_model(model_path)
        assert loaded.model_name == "RandomForest"
        assert loaded.threshold == 0.45

    def test_predictor_execution(self, synthetic_classification_data, tmp_path):
        X, y = synthetic_classification_data
        rf = train_random_forest(X, y, n_estimators=10)
        metadata = ModelMetadata(
            model_name="RandomForest",
            model_version="1.0.0",
            created_at="2026-11-23T00:00:00Z",
            feature_names=list(X.columns),
            threshold=0.45,
            metrics={},
        )
        artifact = ModelArtifact(model=rf, metadata=metadata)
        model_path = save_model(artifact, tmp_path)

        predictor = Predictor.from_path(str(model_path))
        sample_dict = X.iloc[0].to_dict()
        prob, risk, contribs = predictor.predict_features(sample_dict)

        assert 0.0 <= prob <= 1.0
        assert isinstance(risk, RiskLevel)
        assert len(contribs) > 0
