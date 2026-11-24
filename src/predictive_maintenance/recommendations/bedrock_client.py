"""AWS Bedrock Knowledge Base client with local stub fallback.

Architecture:
  - ``BedrockKnowledgeBaseClient``: real boto3 client for Bedrock Retrieve-and-Generate.
    Uses the ``bedrock-agent-runtime`` API (RetrieveAndGenerate or Retrieve + InvokeModel).
  - ``LocalStubKBClient``: drop-in replacement that returns a canned explanation from
    local text templates. Used when ``PM_RUN_MODE=local`` or when AWS is unavailable.
  - ``build_kb_client()``: factory that selects the right backend based on env vars.

The client interface is intentionally narrow: one method ``get_explanation()`` that
takes the prediction context and returns a plain string. This keeps the
recommendation_service.py free from boto3 details.

AWS resources needed (created separately):
  - Bedrock Knowledge Base ID (env: BEDROCK_KB_ID)
  - Bedrock Model ARN (env: BEDROCK_MODEL_ARN, default: Claude 3 Haiku)
  - S3 bucket with equipment manuals / SOPs (already: pm-data-lake-dev-2026)
  - OpenSearch Serverless collection (or Pinecone/Aurora alternative)
  - IAM role with bedrock:RetrieveAndGenerate + bedrock:Retrieve permissions
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod

from predictive_maintenance.schemas.prediction_schema import FailureMode, RiskLevel

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

DEFAULT_MODEL_ARN = (
    "arn:aws:bedrock:ap-southeast-2::foundation-model/anthropic.claude-3-haiku-20240307-v1:0"
)

# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

_FAILURE_MODE_NAMES: dict[FailureMode, str] = {
    FailureMode.TWF: "Tool Wear Failure (TWF)",
    FailureMode.HDF: "Heat Dissipation Failure (HDF)",
    FailureMode.PWF: "Power Failure (PWF)",
    FailureMode.OSF: "Overstrain Failure (OSF)",
    FailureMode.RNF: "Random / Unknown Failure (RNF)",
}


def build_retrieval_query(
    machine_id: str,
    risk_level: RiskLevel,
    failure_modes: list[FailureMode],
    failure_probability: float,
    top_features: list[str] | None = None,
) -> str:
    """Build a natural-language query for the Bedrock KB retrieval step."""
    mode_names = (
        ", ".join(_FAILURE_MODE_NAMES.get(m, m.value) for m in failure_modes)
        if failure_modes
        else "no specific failure mode"
    )
    feature_text = (
        f" Top contributing sensor features: {', '.join(top_features)}."
        if top_features
        else ""
    )
    return (
        f"Machine {machine_id} has {risk_level.value} risk with failure probability "
        f"{failure_probability:.1%}. Detected failure modes: {mode_names}.{feature_text} "
        f"What do the equipment manuals and SOPs say about diagnosing and resolving "
        f"these failure conditions? Include recommended inspection steps and part replacement guidance."
    )


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------


class KnowledgeBaseClient(ABC):
    """Abstract KB client. Swappable between local stub and real Bedrock."""

    @abstractmethod
    def get_explanation(
        self,
        machine_id: str,
        risk_level: RiskLevel,
        failure_modes: list[FailureMode],
        failure_probability: float,
        top_features: list[str] | None = None,
    ) -> str | None:
        """Return an LLM-generated explanation from the KB, or None if unavailable."""


# ---------------------------------------------------------------------------
# Local stub (zero AWS dependency — always works)
# ---------------------------------------------------------------------------

_LOCAL_TEMPLATES: dict[str, str] = {
    "TWF": (
        "According to the equipment SOP (Section 4.2 — Tool Management): tool wear "
        "approaching the replacement threshold increases surface roughness and can cause "
        "catastrophic spindle damage. Replace the cutting tool immediately and log the "
        "event in the CMMS under Work Order type 'Planned Replacement'. After tool change, "
        "run a 5-minute break-in cycle at 70 % feed rate before returning to full production."
    ),
    "HDF": (
        "Per the Thermal Management Manual (Section 7 — Cooling System): a temperature "
        "differential below 8.6 K between process and ambient air indicates insufficient "
        "heat removal. Check coolant concentration (target: 6–8 % emulsion), inspect "
        "nozzle direction and flow rate (minimum 15 L/min), and clean the chip conveyor "
        "to prevent heat accumulation. Restart only after temperature differential recovers."
    ),
    "PWF": (
        "Reference: Drive & Motor Maintenance Manual (Section 3 — Power Anomalies). "
        "Power outside the 3,500–9,000 W envelope indicates either an overloaded drive "
        "or a mechanical binding event. Inspect the spindle load meter, verify the "
        "programmed feed and speed parameters match the material data sheet, and confirm "
        "that the drive fault log shows no overcurrent trip events in the past 24 hours."
    ),
    "OSF": (
        "Per Process Engineering Standard PS-012 (Section 5 — Overstrain Prevention): "
        "the product of tool wear and torque exceeding 11,000 Nm·min indicates the "
        "process is operating beyond its design envelope. Reduce depth-of-cut by 20 % "
        "or replace the tool. If overstrain recurs after tool change, escalate to process "
        "engineering to revise the NC program cutting parameters."
    ),
    "RNF": (
        "No matched failure signature found in the equipment knowledge base. "
        "Per General Fault Diagnosis Procedure GFD-001: when anomalous behaviour cannot "
        "be classified, perform a Level 2 inspection covering: (1) vibration spectrum "
        "analysis, (2) electrical insulation resistance test, (3) lubrication sample "
        "analysis, and (4) review of recent parameter change logs. Document findings "
        "and escalate if the machine fails the inspection."
    ),
    "default": (
        "No specific SOP reference found for the current operating condition. "
        "Consult the General Preventive Maintenance Schedule (PM-SCH-001) and perform "
        "a visual and functional inspection of all major machine assemblies."
    ),
}


class LocalStubKBClient(KnowledgeBaseClient):
    """Offline Knowledge Base stub using canned SOP text templates.

    Returns deterministic text that resembles what the Bedrock KB would return
    for the given failure mode combination. Used in local development and tests.
    """

    def get_explanation(
        self,
        machine_id: str,
        risk_level: RiskLevel,
        failure_modes: list[FailureMode],
        failure_probability: float,
        top_features: list[str] | None = None,
    ) -> str | None:
        if risk_level == RiskLevel.LOW and not failure_modes:
            return None  # No explanation needed for routine low-risk readings

        if not failure_modes:
            return _LOCAL_TEMPLATES["default"]

        # Combine templates for all detected modes
        parts: list[str] = []
        for mode in failure_modes:
            text = _LOCAL_TEMPLATES.get(mode.value)
            if text:
                parts.append(f"[{mode.value}] {text}")

        return "\n\n".join(parts) if parts else _LOCAL_TEMPLATES["default"]


# ---------------------------------------------------------------------------
# Real Bedrock client (boto3 — only used when PM_RUN_MODE=aws)
# ---------------------------------------------------------------------------


class BedrockKnowledgeBaseClient(KnowledgeBaseClient):
    """Real Bedrock Retrieve-and-Generate client.

    Requires:
      - AWS credentials with bedrock:RetrieveAndGenerate permission
      - BEDROCK_KB_ID environment variable set to the Knowledge Base ID
      - BEDROCK_MODEL_ARN environment variable (optional, defaults to Claude Haiku)

    Falls back to None (no explanation) if Bedrock is unavailable rather than
    crashing the prediction pipeline.
    """

    def __init__(self, kb_id: str, model_arn: str = DEFAULT_MODEL_ARN, region: str = "ap-southeast-2") -> None:
        self.kb_id = kb_id
        self.model_arn = model_arn
        self.region = region
        self._client = None  # Lazy initialisation

    def _get_client(self):
        if self._client is None:
            import boto3
            self._client = boto3.client("bedrock-agent-runtime", region_name=self.region)
        return self._client

    def get_explanation(
        self,
        machine_id: str,
        risk_level: RiskLevel,
        failure_modes: list[FailureMode],
        failure_probability: float,
        top_features: list[str] | None = None,
    ) -> str | None:
        if risk_level == RiskLevel.LOW and not failure_modes:
            return None

        query = build_retrieval_query(
            machine_id=machine_id,
            risk_level=risk_level,
            failure_modes=failure_modes,
            failure_probability=failure_probability,
            top_features=top_features,
        )

        try:
            client = self._get_client()
            response = client.retrieve_and_generate(
                input={"text": query},
                retrieveAndGenerateConfiguration={
                    "type": "KNOWLEDGE_BASE",
                    "knowledgeBaseConfiguration": {
                        "knowledgeBaseId": self.kb_id,
                        "modelArn": self.model_arn,
                        "retrievalConfiguration": {
                            "vectorSearchConfiguration": {"numberOfResults": 3}
                        },
                    },
                },
            )
            return response["output"]["text"]
        except Exception as exc:
            logger.warning("Bedrock KB call failed; returning None: %s", exc)
            return None


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_kb_client() -> KnowledgeBaseClient:
    """Factory: returns real Bedrock client or local stub based on env vars.

    Decision logic:
      1. If PM_RUN_MODE != 'aws'  → LocalStubKBClient (always safe)
      2. If BEDROCK_KB_ID not set → LocalStubKBClient with a warning
      3. Otherwise               → BedrockKnowledgeBaseClient
    """
    run_mode = os.environ.get("PM_RUN_MODE", "local").lower()
    kb_id = os.environ.get("BEDROCK_KB_ID", "")
    model_arn = os.environ.get("BEDROCK_MODEL_ARN", DEFAULT_MODEL_ARN)
    region = os.environ.get("AWS_REGION", "ap-southeast-2")

    if run_mode != "aws":
        logger.info("PM_RUN_MODE=%s — using LocalStubKBClient (no Bedrock calls).", run_mode)
        return LocalStubKBClient()

    if not kb_id:
        logger.warning(
            "PM_RUN_MODE=aws but BEDROCK_KB_ID is not set — falling back to LocalStubKBClient."
        )
        return LocalStubKBClient()

    logger.info("Using BedrockKnowledgeBaseClient (KB=%s, model=%s).", kb_id, model_arn)
    return BedrockKnowledgeBaseClient(kb_id=kb_id, model_arn=model_arn, region=region)
