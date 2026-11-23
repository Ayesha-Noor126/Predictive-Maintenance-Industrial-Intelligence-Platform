"""Model persistence and metadata registry."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

logger = logging.getLogger(__name__)


@dataclass
class ModelMetadata:
    """Metadata recorded for an approved model artifact."""

    model_name: str
    model_version: str
    created_at: str
    feature_names: list[str]
    threshold: float
    metrics: dict[str, Any]
    random_seed: int = 42
    hyperparameters: dict[str, Any] = None


@dataclass
class ModelArtifact:
    """Complete bundle containing model estimator and operational metadata."""

    model: Any
    metadata: ModelMetadata

    @property
    def feature_names(self) -> list[str]:
        return self.metadata.feature_names

    @property
    def threshold(self) -> float:
        return self.metadata.threshold

    @property
    def model_name(self) -> str:
        return self.metadata.model_name

    @property
    def model_version(self) -> str:
        return self.metadata.model_version


def save_model(
    artifact: ModelArtifact,
    output_dir: str | Path,
    filename: str = "approved_model.joblib",
) -> Path:
    """Save model artifact and accompanying metadata JSON to directory."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = out_dir / filename
    meta_path = out_dir / (model_path.stem + "_metadata.json")

    joblib.dump(artifact, model_path)
    meta_path.write_text(json.dumps(asdict(artifact.metadata), indent=2), encoding="utf-8")

    logger.info("Saved model artifact to %s and metadata to %s", model_path, meta_path)
    return model_path


def load_model(model_path: str | Path) -> ModelArtifact:
    """Load model artifact from disk."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")

    artifact = joblib.load(path)
    if not isinstance(artifact, ModelArtifact):
        raise TypeError(f"Loaded object is not a ModelArtifact: {type(artifact)}")

    logger.info("Loaded model '%s' (version: %s)", artifact.model_name, artifact.model_version)
    return artifact
