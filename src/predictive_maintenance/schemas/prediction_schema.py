"""Common prediction output contract shared by batch and streaming pipelines."""

from __future__ import annotations

from enum import Enum

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from predictive_maintenance.schemas.sensor_schema import DataSource, MachineId


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class FailureMode(str, Enum):
    """AI4I failure modes. These labels can overlap (a record can have several)."""

    TWF = "TWF"  # tool wear failure
    HDF = "HDF"  # heat dissipation failure
    PWF = "PWF"  # power failure
    OSF = "OSF"  # overstrain failure
    RNF = "RNF"  # random failure


class FeatureContribution(BaseModel):
    """One SHAP-derived feature contribution.

    This describes how the model's output was influenced by a feature. It is
    NOT a causal explanation of why a physical machine fails.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature: str
    contribution: float


class Recommendation(BaseModel):
    """Maintenance recommendation with explicit provenance of each part."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rule_based_actions: list[str] = Field(default_factory=list, description="Deterministic rule-engine suggestions.")
    llm_explanation: str | None = Field(default=None, description="Bedrock-generated context. Never replaces the rules.")
    disclaimer: str = "Suggestions are illustrative, not a verified engineering diagnosis."


class PredictionResult(BaseModel):
    """Prediction record produced identically by batch and streaming paths."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    machine_id: MachineId
    timestamp: AwareDatetime
    source: DataSource
    failure_probability: float = Field(ge=0.0, le=1.0)
    risk_level: RiskLevel
    model_version: str | None = Field(default=None, description="Registered model version used for this prediction.")
    possible_failure_modes: list[FailureMode] = Field(default_factory=list)
    top_contributing_features: list[FeatureContribution] = Field(default_factory=list)
    recommendation: Recommendation | None = None
    is_synthetic_metadata: bool = False
