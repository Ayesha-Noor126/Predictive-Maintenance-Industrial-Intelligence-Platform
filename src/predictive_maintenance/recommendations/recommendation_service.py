"""Maintenance Recommendation Service — Phase 7.

Orchestrates the two recommendation sources:
  1. Rule engine (rule_engine.py)   — always runs, deterministic, local.
  2. Bedrock KB client              — optional, async-safe, falls back gracefully.

The result is populated into the ``Recommendation`` field of ``PredictionResult``.

Usage (local, no AWS):
    service = RecommendationService()          # uses LocalStubKBClient
    result = prediction_service.predict_reading(reading)
    result_with_rec = service.enrich(result)   # returns new PredictionResult

Usage (AWS Bedrock):
    Set env vars: PM_RUN_MODE=aws, BEDROCK_KB_ID=<id>
    service = RecommendationService()          # uses BedrockKnowledgeBaseClient automatically
"""

from __future__ import annotations

import logging

from predictive_maintenance.recommendations.bedrock_client import KnowledgeBaseClient, build_kb_client
from predictive_maintenance.recommendations.rule_engine import get_rule_based_actions
from predictive_maintenance.schemas.prediction_schema import (
    PredictionResult,
    Recommendation,
)

logger = logging.getLogger(__name__)

DISCLAIMER = (
    "Suggestions are illustrative and based on AI4I failure-mode heuristics. "
    "They are NOT a verified engineering diagnosis. Always follow your site's "
    "safety procedures and consult a qualified maintenance engineer."
)


class RecommendationService:
    """Enriches a PredictionResult with rule-based and optionally KB-based recommendations.

    Parameters
    ----------
    kb_client:
        A KnowledgeBaseClient instance. If None, one is built from env vars via
        ``build_kb_client()`` (which returns a local stub when PM_RUN_MODE != 'aws').
    enable_llm:
        Whether to call the KB client at all. Set False in tests or batch runs
        where LLM latency is unacceptable.
    """

    def __init__(
        self,
        kb_client: KnowledgeBaseClient | None = None,
        enable_llm: bool = True,
    ) -> None:
        self.kb_client: KnowledgeBaseClient = kb_client or build_kb_client()
        self.enable_llm = enable_llm

    def enrich(self, result: PredictionResult, explain_top_k: int = 3) -> PredictionResult:
        """Return a new PredictionResult with the recommendation field populated.

        Parameters
        ----------
        result:
            PredictionResult produced by Phase 5 PredictionService.
        explain_top_k:
            Number of top feature names to pass to the KB query for context.

        Returns
        -------
        PredictionResult
            Identical to ``result`` but with ``recommendation`` set.
            The original result is not mutated (Pydantic frozen=True).
        """
        # 1. Rule-based actions (always runs, never fails)
        actions = get_rule_based_actions(
            failure_modes=list(result.possible_failure_modes),
            risk_level=result.risk_level,
        )

        # 2. KB/LLM explanation (optional, fails gracefully)
        llm_text: str | None = None
        if self.enable_llm:
            top_feature_names = [
                fc.feature for fc in result.top_contributing_features[:explain_top_k]
            ]
            try:
                llm_text = self.kb_client.get_explanation(
                    machine_id=result.machine_id,
                    risk_level=result.risk_level,
                    failure_modes=list(result.possible_failure_modes),
                    failure_probability=result.failure_probability,
                    top_features=top_feature_names or None,
                )
            except Exception as exc:
                logger.warning("KB explanation failed; continuing without LLM text: %s", exc)
                llm_text = None

        recommendation = Recommendation(
            rule_based_actions=actions,
            llm_explanation=llm_text,
            disclaimer=DISCLAIMER,
        )

        # Build new PredictionResult with recommendation attached
        # Pydantic v2 frozen model — use model_copy(update=...)
        return result.model_copy(update={"recommendation": recommendation})

    def enrich_batch(
        self,
        results: list[PredictionResult],
        enable_llm_per_item: bool = False,
    ) -> list[PredictionResult]:
        """Enrich a batch of prediction results.

        Parameters
        ----------
        results:
            Batch of PredictionResult objects.
        enable_llm_per_item:
            If False (default), LLM is skipped for batch to avoid per-item latency.
            Rule-based actions are always generated.

        Returns
        -------
        list[PredictionResult]
            New list with recommendations attached.
        """
        enriched: list[PredictionResult] = []
        for result in results:
            # Temporarily override LLM flag for batch
            original_enable = self.enable_llm
            self.enable_llm = enable_llm_per_item
            try:
                enriched.append(self.enrich(result))
            finally:
                self.enable_llm = original_enable
        return enriched
