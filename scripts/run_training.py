#!/usr/bin/env python3
"""Run model training, comparative evaluation, threshold tuning, and model export.

Usage::

    python scripts/run_training.py
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

# Ensure src/ is importable
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from predictive_maintenance.ml.evaluate import compare_models, evaluate_model, tune_threshold
from predictive_maintenance.ml.explain import ShapExplainerWrapper
from predictive_maintenance.ml.model_loader import ModelArtifact, ModelMetadata, save_model
from predictive_maintenance.ml.train import load_dataset, split_data, train_all_models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_training")


def main() -> None:
    features_path = _PROJECT_ROOT / "data" / "processed" / "features" / "features.parquet"
    labels_path = _PROJECT_ROOT / "data" / "processed" / "labels" / "labels.csv"
    output_dir = _PROJECT_ROOT / "models"

    if not features_path.exists() or not labels_path.exists():
        logger.error("Features or labels not found. Ensure Phase 2 and Phase 3 pipelines have run.")
        sys.exit(1)

    # 1. Load Data
    logger.info("Loading features and target labels...")
    X, y = load_dataset(features_path, labels_path)

    # 2. Stratified Train / Val / Test Split
    splits = split_data(X, y, val_size=0.15, test_size=0.15, random_state=42)

    # 3. Train all candidate models
    logger.info("Training candidate models (Logistic Regression, Random Forest, XGBoost)...")
    models = train_all_models(splits.X_train, splits.y_train, random_state=42)

    # 4. Tune decision thresholds on Validation set
    tuned_thresholds = {}
    for name, model in models.items():
        opt_thresh, _ = tune_threshold(model, splits.X_val, splits.y_val)
        tuned_thresholds[name] = opt_thresh

    # 5. Comparative Evaluation on Validation Set
    val_comparison = compare_models(models, splits.X_val, splits.y_val, thresholds=tuned_thresholds)
    print("\n" + "=" * 90)
    print("VALIDATION SET MODEL COMPARISON (Ranked by PR-AUC):")
    print("=" * 90)
    print(val_comparison.to_string(index=False))
    print("=" * 90 + "\n")

    # 6. Select Best Model (highest PR-AUC)
    best_model_name = val_comparison.iloc[0]["model_name"]
    best_model = models[best_model_name]
    best_threshold = tuned_thresholds[best_model_name]
    logger.info("Selected best candidate: %s with tuned threshold: %.4f", best_model_name, best_threshold)

    # 7. Final Independent Evaluation on Test Set
    test_metrics = evaluate_model(
        best_model,
        splits.X_test,
        splits.y_test,
        model_name=best_model_name,
        threshold=best_threshold,
    )
    print("=" * 90)
    print(f"FINAL TEST SET EVALUATION ({best_model_name} @ threshold={best_threshold:.4f}):")
    print("=" * 90)
    for k, v in test_metrics.to_dict().items():
        print(f"  {k:<20}: {v}")
    print("=" * 90 + "\n")

    # 8. SHAP Feature Explanation Preview
    logger.info("Computing SHAP explanations on test sample...")
    explainer = ShapExplainerWrapper(
        model=best_model,
        feature_names=splits.feature_names,
        background_data=splits.X_train.sample(100, random_state=42),
    )
    sample_obs = splits.X_test.iloc[0]
    sample_contributions = explainer.explain_instance(sample_obs, top_k=5)
    print("=" * 90)
    print(f"TOP SHAP CONTRIBUTIONS FOR SAMPLE OBSERVATION (Actual Failure={splits.y_test.iloc[0]}):")
    print("=" * 90)
    for c in sample_contributions:
        print(f"  {c.feature:<25}: {c.contribution:+.4f}")
    print("=" * 90 + "\n")

    # 9. Register and Export Approved Model Artifact
    # Extract model parameters for full reproducibility
    params = best_model.get_params() if hasattr(best_model, "get_params") else {}
    # Convert any non-serializable param to str
    serializable_params = {k: v for k, v in params.items() if isinstance(v, (int, float, str, bool, list, type(None)))}

    metadata = ModelMetadata(
        model_name=best_model_name,
        model_version="1.0.0",
        created_at=datetime.now(timezone.utc).isoformat(),
        feature_names=splits.feature_names,
        threshold=best_threshold,
        metrics=test_metrics.to_dict(),
        random_seed=42,
        hyperparameters=serializable_params,
    )
    artifact = ModelArtifact(model=best_model, metadata=metadata)
    saved_path = save_model(artifact, output_dir=output_dir)
    print(f"Approved model successfully exported to: {saved_path}\n")


if __name__ == "__main__":
    main()
