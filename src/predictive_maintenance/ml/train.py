"""Model training pipelines for predictive maintenance failure classification.

Handles stratified data splitting, class imbalance mitigation, and training of:
  1. Logistic Regression (baseline with StandardScaler pipeline)
  2. Random Forest (with balanced class weights)
  3. XGBoost (with scale_pos_weight for severe class imbalance)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)


@dataclass
class DatasetSplits:
    """Holds stratified train, validation, and test datasets."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    feature_names: list[str]


def load_dataset(
    features_path: str | Path,
    labels_path: str | Path,
    target_column: str = "Machine failure",
) -> tuple[pd.DataFrame, pd.Series]:
    """Load feature matrix and target series from storage.

    Parameters
    ----------
    features_path : str or Path
        Path to features Parquet file.
    labels_path : str or Path
        Path to labels CSV file.
    target_column : str, default "Machine failure"
        Name of target column.

    Returns
    -------
    X : pd.DataFrame
        Operating condition features.
    y : pd.Series
        Binary target (0 = normal, 1 = failure).
    """
    X = pd.read_parquet(features_path)
    labels_df = pd.read_csv(labels_path)

    if target_column not in labels_df.columns:
        raise ValueError(f"Target column '{target_column}' not found in labels file.")

    y = labels_df[target_column].astype(int)

    if len(X) != len(y):
        raise ValueError(f"Mismatch: X has {len(X)} rows but y has {len(y)} rows.")

    logger.info("Loaded dataset: %d rows, %d features, positive class ratio: %.2f%%", len(X), len(X.columns), (y.mean() * 100))
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> DatasetSplits:
    """Perform stratified split into train, validation, and test sets.

    Preserves the rare failure class proportion across all three sets.
    """
    # First split off the test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # Then split remainder into train and validation
    adjusted_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=adjusted_val_size, stratify=y_temp, random_state=random_state
    )

    logger.info(
        "Dataset split complete: Train=%d (%d pos), Val=%d (%d pos), Test=%d (%d pos)",
        len(X_train), int(y_train.sum()),
        len(X_val), int(y_val.sum()),
        len(X_test), int(y_test.sum()),
    )

    return DatasetSplits(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        feature_names=list(X.columns),
    )


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> Pipeline:
    """Train baseline Logistic Regression with StandardScaler pipeline."""
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    logger.info("Trained Logistic Regression baseline")
    return pipeline


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = 100,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Train Random Forest classifier with balanced class weights."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced",
        max_depth=10,
        min_samples_split=5,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    logger.info("Trained Random Forest classifier (%d trees)", n_estimators)
    return model


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = 100,
    random_state: int = 42,
) -> XGBClassifier:
    """Train XGBoost with scale_pos_weight for class imbalance."""
    num_neg = int((y_train == 0).sum())
    num_pos = int((y_train == 1).sum())
    scale_pos = (num_neg / num_pos) if num_pos > 0 else 1.0

    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=5,
        learning_rate=0.08,
        scale_pos_weight=scale_pos,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    logger.info("Trained XGBoost classifier (scale_pos_weight=%.2f)", scale_pos)
    return model


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train all candidate models and return in a dictionary."""
    return {
        "LogisticRegression": train_logistic_regression(X_train, y_train, random_state),
        "RandomForest": train_random_forest(X_train, y_train, random_state=random_state),
        "XGBoost": train_xgboost(X_train, y_train, random_state=random_state),
    }
