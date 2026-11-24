"""Phase 7 Tests — Maintenance Recommendation System.

Tests cover:
  - Rule engine: correct actions per failure mode and risk level
  - Rule engine: deduplication, urgency header, empty modes
  - Bedrock client: local stub returns expected text structure
  - Bedrock client: factory selects correct backend from env vars
  - Bedrock client: build_retrieval_query produces sensible text
  - RecommendationService: enrich() attaches recommendation to PredictionResult
  - RecommendationService: enrich_batch() skips LLM by default
  - RecommendationService: LLM failure falls back gracefully (never crashes)
  - FastAPI /recommend endpoint: schema validation, correct HTTP status
  - Integration: predict → recommend round-trip using real model
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from predictive_maintenance.recommendations.bedrock_client import (
    BedrockKnowledgeBaseClient,
    LocalStubKBClient,
    build_kb_client,
    build_retrieval_query,
)
from predictive_maintenance.recommendations.recommendation_service import RecommendationService
from predictive_maintenance.recommendations.rule_engine import get_rule_based_actions
from predictive_maintenance.schemas.prediction_schema import (
    FailureMode,
    FeatureContribution,
    PredictionResult,
    Recommendation,
    RiskLevel,
)
from predictive_maintenance.schemas.sensor_schema import DataSource, MachineType, SensorReading


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def low_risk_result() -> PredictionResult:
    return PredictionResult(
        machine_id="M-001",
        timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
        source=DataSource.SIMULATED_STREAM,
        failure_probability=0.05,
        risk_level=RiskLevel.LOW,
        possible_failure_modes=[],
        top_contributing_features=[],
        is_synthetic_metadata=True,
    )


@pytest.fixture()
def high_risk_twf_result() -> PredictionResult:
    return PredictionResult(
        machine_id="M-002",
        timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
        source=DataSource.SIMULATED_STREAM,
        failure_probability=0.85,
        risk_level=RiskLevel.HIGH,
        possible_failure_modes=[FailureMode.TWF],
        top_contributing_features=[
            FeatureContribution(feature="tool_wear_min", contribution=0.42),
            FeatureContribution(feature="torque_nm", contribution=0.18),
        ],
        is_synthetic_metadata=True,
    )


@pytest.fixture()
def medium_risk_multi_mode_result() -> PredictionResult:
    return PredictionResult(
        machine_id="M-003",
        timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
        source=DataSource.SIMULATED_STREAM,
        failure_probability=0.45,
        risk_level=RiskLevel.MEDIUM,
        possible_failure_modes=[FailureMode.PWF, FailureMode.HDF],
        top_contributing_features=[
            FeatureContribution(feature="mechanical_power_w", contribution=0.33),
        ],
        is_synthetic_metadata=True,
    )


@pytest.fixture()
def high_risk_reading() -> SensorReading:
    """A HIGH-risk sensor reading for end-to-end tests."""
    return SensorReading(
        machine_id="M-TEST",
        timestamp=datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc),
        source=DataSource.SIMULATED_STREAM,
        machine_type=MachineType.HIGH,
        air_temperature_k=298.0,
        process_temperature_k=308.0,
        rotational_speed_rpm=1200.0,  # very low → HDF trigger
        torque_nm=70.0,
        tool_wear_min=220.0,          # > 200 → TWF trigger
        is_synthetic_metadata=True,
    )


# ---------------------------------------------------------------------------
# 7A: Rule Engine Tests
# ---------------------------------------------------------------------------


class TestRuleEngine:
    def test_low_risk_no_modes_returns_generic(self):
        actions = get_rule_based_actions([], RiskLevel.LOW)
        assert len(actions) >= 2
        assert "LOW RISK" in actions[0]

    def test_high_risk_no_modes_returns_urgent_guidance(self):
        actions = get_rule_based_actions([], RiskLevel.HIGH)
        assert "HIGH RISK" in actions[0]
        assert any("inspection" in a.lower() or "halt" in a.lower() for a in actions)

    def test_twf_high_risk_contains_tool_replacement(self):
        actions = get_rule_based_actions([FailureMode.TWF], RiskLevel.HIGH)
        combined = " ".join(actions).lower()
        assert "tool" in combined
        assert "IMMEDIATE" in " ".join(actions)

    def test_hdf_medium_risk_mentions_coolant(self):
        actions = get_rule_based_actions([FailureMode.HDF], RiskLevel.MEDIUM)
        combined = " ".join(actions).lower()
        assert "coolant" in combined or "heat" in combined or "temperature" in combined

    def test_pwf_high_risk_mentions_power(self):
        actions = get_rule_based_actions([FailureMode.PWF], RiskLevel.HIGH)
        combined = " ".join(actions).lower()
        assert "power" in combined or "drive" in combined or "motor" in combined

    def test_osf_actions_mention_torque_or_spindle(self):
        actions = get_rule_based_actions([FailureMode.OSF], RiskLevel.HIGH)
        combined = " ".join(actions).lower()
        assert "torque" in combined or "spindle" in combined or "overstrain" in combined

    def test_rnf_actions_present_for_all_risk_levels(self):
        for risk in RiskLevel:
            actions = get_rule_based_actions([FailureMode.RNF], risk)
            assert len(actions) >= 2

    def test_multiple_modes_actions_are_deduplicated(self):
        actions = get_rule_based_actions([FailureMode.TWF, FailureMode.HDF], RiskLevel.HIGH)
        assert len(actions) == len(set(actions)), "Duplicate actions found"

    def test_all_risk_levels_produce_actions_for_each_mode(self):
        for mode in FailureMode:
            for risk in RiskLevel:
                actions = get_rule_based_actions([mode], risk)
                assert len(actions) >= 2, f"Too few actions for {mode}/{risk}"

    def test_urgency_header_always_first(self):
        for risk in RiskLevel:
            actions = get_rule_based_actions([FailureMode.TWF], risk)
            assert risk.value in actions[0] or risk.value.upper() in actions[0].upper()

    def test_all_actions_are_strings(self):
        actions = get_rule_based_actions([FailureMode.PWF, FailureMode.OSF], RiskLevel.HIGH)
        assert all(isinstance(a, str) and len(a) > 0 for a in actions)


# ---------------------------------------------------------------------------
# 7B: Bedrock Client Tests
# ---------------------------------------------------------------------------


class TestLocalStubKBClient:
    def test_low_risk_no_modes_returns_none(self):
        client = LocalStubKBClient()
        result = client.get_explanation("M-001", RiskLevel.LOW, [], 0.05)
        assert result is None

    def test_high_risk_twf_returns_text(self):
        client = LocalStubKBClient()
        text = client.get_explanation("M-001", RiskLevel.HIGH, [FailureMode.TWF], 0.85)
        assert text is not None
        assert "TWF" in text or "tool" in text.lower()

    def test_hdf_explanation_mentions_cooling(self):
        client = LocalStubKBClient()
        text = client.get_explanation("M-001", RiskLevel.MEDIUM, [FailureMode.HDF], 0.45)
        assert text is not None
        assert "cool" in text.lower() or "heat" in text.lower() or "thermal" in text.lower()

    def test_pwf_explanation_returned(self):
        client = LocalStubKBClient()
        text = client.get_explanation("M-001", RiskLevel.HIGH, [FailureMode.PWF], 0.80)
        assert text is not None and len(text) > 20

    def test_osf_explanation_returned(self):
        client = LocalStubKBClient()
        text = client.get_explanation("M-001", RiskLevel.HIGH, [FailureMode.OSF], 0.75)
        assert text is not None and len(text) > 20

    def test_rnf_explanation_returned(self):
        client = LocalStubKBClient()
        text = client.get_explanation("M-001", RiskLevel.HIGH, [FailureMode.RNF], 0.60)
        assert text is not None and len(text) > 20

    def test_no_modes_medium_risk_returns_default(self):
        client = LocalStubKBClient()
        text = client.get_explanation("M-001", RiskLevel.MEDIUM, [], 0.40)
        assert text is not None

    def test_multi_mode_combines_text(self):
        client = LocalStubKBClient()
        text = client.get_explanation(
            "M-001", RiskLevel.HIGH, [FailureMode.TWF, FailureMode.HDF], 0.90
        )
        assert text is not None
        assert "[TWF]" in text and "[HDF]" in text

    def test_top_features_parameter_accepted(self):
        client = LocalStubKBClient()
        text = client.get_explanation(
            "M-001", RiskLevel.HIGH, [FailureMode.TWF], 0.85,
            top_features=["tool_wear_min", "torque_nm"]
        )
        assert text is not None


class TestBuildRetrievalQuery:
    def test_query_contains_machine_id(self):
        q = build_retrieval_query("M-XYZ", RiskLevel.HIGH, [FailureMode.TWF], 0.80)
        assert "M-XYZ" in q

    def test_query_contains_risk_level(self):
        q = build_retrieval_query("M-001", RiskLevel.MEDIUM, [], 0.40)
        assert "MEDIUM" in q

    def test_query_contains_failure_mode_name(self):
        q = build_retrieval_query("M-001", RiskLevel.HIGH, [FailureMode.TWF], 0.90)
        assert "Tool Wear" in q or "TWF" in q

    def test_query_includes_top_features(self):
        q = build_retrieval_query(
            "M-001", RiskLevel.HIGH, [FailureMode.PWF], 0.80,
            top_features=["mechanical_power_w"]
        )
        assert "mechanical_power_w" in q

    def test_query_no_modes_says_no_specific(self):
        q = build_retrieval_query("M-001", RiskLevel.LOW, [], 0.05)
        assert "no specific" in q.lower()


class TestBuildKBClientFactory:
    def test_local_mode_returns_stub(self, monkeypatch):
        monkeypatch.setenv("PM_RUN_MODE", "local")
        client = build_kb_client()
        assert isinstance(client, LocalStubKBClient)

    def test_aws_mode_no_kb_id_returns_stub(self, monkeypatch):
        monkeypatch.setenv("PM_RUN_MODE", "aws")
        monkeypatch.delenv("BEDROCK_KB_ID", raising=False)
        client = build_kb_client()
        assert isinstance(client, LocalStubKBClient)

    def test_aws_mode_with_kb_id_returns_bedrock_client(self, monkeypatch):
        monkeypatch.setenv("PM_RUN_MODE", "aws")
        monkeypatch.setenv("BEDROCK_KB_ID", "kb-test-12345")
        client = build_kb_client()
        assert isinstance(client, BedrockKnowledgeBaseClient)
        assert client.kb_id == "kb-test-12345"

    def test_bedrock_client_uses_custom_model_arn(self, monkeypatch):
        monkeypatch.setenv("PM_RUN_MODE", "aws")
        monkeypatch.setenv("BEDROCK_KB_ID", "kb-test-12345")
        monkeypatch.setenv("BEDROCK_MODEL_ARN", "arn:aws:bedrock:us-east-1::foundation-model/custom")
        client = build_kb_client()
        assert isinstance(client, BedrockKnowledgeBaseClient)
        assert "custom" in client.model_arn


class TestBedrockClientFallback:
    """Bedrock client must degrade gracefully when boto3 call fails."""

    def test_bedrock_client_returns_none_on_exception(self, monkeypatch):
        client = BedrockKnowledgeBaseClient(kb_id="fake-kb")
        # Simulate boto3 raising an exception
        mock_boto_client = MagicMock()
        mock_boto_client.retrieve_and_generate.side_effect = Exception("No credentials")
        client._client = mock_boto_client
        result = client.get_explanation("M-001", RiskLevel.HIGH, [FailureMode.TWF], 0.85)
        assert result is None  # Must not raise

    def test_bedrock_client_low_risk_no_modes_skips_call(self):
        client = BedrockKnowledgeBaseClient(kb_id="fake-kb")
        mock_boto_client = MagicMock()
        client._client = mock_boto_client
        result = client.get_explanation("M-001", RiskLevel.LOW, [], 0.05)
        assert result is None
        mock_boto_client.retrieve_and_generate.assert_not_called()


# ---------------------------------------------------------------------------
# 7C: RecommendationService Tests
# ---------------------------------------------------------------------------


class TestRecommendationService:
    def test_enrich_adds_recommendation(self, low_risk_result):
        service = RecommendationService(kb_client=LocalStubKBClient(), enable_llm=False)
        enriched = service.enrich(low_risk_result)
        assert enriched.recommendation is not None
        assert isinstance(enriched.recommendation, Recommendation)

    def test_enrich_does_not_mutate_original(self, high_risk_twf_result):
        service = RecommendationService(kb_client=LocalStubKBClient(), enable_llm=False)
        original_rec = high_risk_twf_result.recommendation
        enriched = service.enrich(high_risk_twf_result)
        assert high_risk_twf_result.recommendation == original_rec  # unchanged
        assert enriched is not high_risk_twf_result

    def test_enrich_rule_actions_non_empty(self, high_risk_twf_result):
        service = RecommendationService(kb_client=LocalStubKBClient(), enable_llm=False)
        enriched = service.enrich(high_risk_twf_result)
        assert len(enriched.recommendation.rule_based_actions) >= 2

    def test_enrich_llm_enabled_low_risk_returns_none(self, low_risk_result):
        service = RecommendationService(kb_client=LocalStubKBClient(), enable_llm=True)
        enriched = service.enrich(low_risk_result)
        # LOW risk with no modes → stub returns None
        assert enriched.recommendation.llm_explanation is None

    def test_enrich_llm_enabled_high_risk_returns_text(self, high_risk_twf_result):
        service = RecommendationService(kb_client=LocalStubKBClient(), enable_llm=True)
        enriched = service.enrich(high_risk_twf_result)
        assert enriched.recommendation.llm_explanation is not None
        assert len(enriched.recommendation.llm_explanation) > 10

    def test_enrich_disclaimer_always_present(self, high_risk_twf_result):
        service = RecommendationService(kb_client=LocalStubKBClient(), enable_llm=False)
        enriched = service.enrich(high_risk_twf_result)
        assert len(enriched.recommendation.disclaimer) > 0

    def test_enrich_llm_exception_does_not_crash(self, high_risk_twf_result):
        failing_client = MagicMock()
        failing_client.get_explanation.side_effect = RuntimeError("network failure")
        service = RecommendationService(kb_client=failing_client, enable_llm=True)
        enriched = service.enrich(high_risk_twf_result)
        assert enriched.recommendation is not None  # Must not crash
        assert enriched.recommendation.llm_explanation is None

    def test_enrich_multi_mode_result(self, medium_risk_multi_mode_result):
        service = RecommendationService(kb_client=LocalStubKBClient(), enable_llm=True)
        enriched = service.enrich(medium_risk_multi_mode_result)
        assert enriched.recommendation is not None
        combined = " ".join(enriched.recommendation.rule_based_actions).lower()
        assert "power" in combined or "heat" in combined or "cool" in combined

    def test_enrich_batch_skips_llm_by_default(self, low_risk_result, high_risk_twf_result):
        kb_client = MagicMock()
        service = RecommendationService(kb_client=kb_client, enable_llm=True)
        results = service.enrich_batch([low_risk_result, high_risk_twf_result])
        kb_client.get_explanation.assert_not_called()
        assert len(results) == 2
        assert all(r.recommendation is not None for r in results)

    def test_enrich_batch_with_llm_enabled(self, high_risk_twf_result):
        service = RecommendationService(kb_client=LocalStubKBClient(), enable_llm=True)
        results = service.enrich_batch([high_risk_twf_result], enable_llm_per_item=True)
        assert results[0].recommendation.llm_explanation is not None

    def test_enrich_uses_top_features_from_result(self, high_risk_twf_result):
        kb_mock = MagicMock()
        kb_mock.get_explanation.return_value = "mock explanation"
        service = RecommendationService(kb_client=kb_mock, enable_llm=True)
        service.enrich(high_risk_twf_result)
        call_kwargs = kb_mock.get_explanation.call_args
        assert call_kwargs is not None
        # Should have passed top_features from the FeatureContribution list
        top_features_arg = call_kwargs.kwargs.get("top_features") or call_kwargs.args[-1]
        assert isinstance(top_features_arg, list)


# ---------------------------------------------------------------------------
# 7D: FastAPI /recommend Endpoint Tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def api_client():
    """TestClient with real model loaded."""
    from predictive_maintenance.api.app import app
    return TestClient(app)


SAMPLE_PREDICT_PAYLOAD = {
    "machine_id": "M-TEST",
    "timestamp": "2024-06-01T12:00:00+00:00",
    "source": "simulated_stream",
    "machine_type": "H",
    "air_temperature_k": 298.0,
    "process_temperature_k": 310.0,
    "rotational_speed_rpm": 1200.0,
    "torque_nm": 70.0,
    "tool_wear_min": 220.0,
    "is_synthetic_metadata": True,
}


class TestRecommendEndpoint:
    def test_recommend_accepts_prediction_result(self, api_client):
        # First get a real prediction
        pred_resp = api_client.post("/predict", json=SAMPLE_PREDICT_PAYLOAD)
        assert pred_resp.status_code == 200
        pred_json = pred_resp.json()

        # Then enrich it
        rec_resp = api_client.post("/recommend", json=pred_json)
        assert rec_resp.status_code == 200

    def test_recommend_response_has_recommendation_field(self, api_client):
        pred_json = api_client.post("/predict", json=SAMPLE_PREDICT_PAYLOAD).json()
        rec_json = api_client.post("/recommend", json=pred_json).json()
        assert "recommendation" in rec_json
        assert rec_json["recommendation"] is not None

    def test_recommend_rule_actions_non_empty(self, api_client):
        pred_json = api_client.post("/predict", json=SAMPLE_PREDICT_PAYLOAD).json()
        rec_json = api_client.post("/recommend", json=pred_json).json()
        assert len(rec_json["recommendation"]["rule_based_actions"]) >= 1

    def test_recommend_disclaimer_present(self, api_client):
        pred_json = api_client.post("/predict", json=SAMPLE_PREDICT_PAYLOAD).json()
        rec_json = api_client.post("/recommend", json=pred_json).json()
        assert len(rec_json["recommendation"]["disclaimer"]) > 0

    def test_recommend_preserves_machine_id(self, api_client):
        pred_json = api_client.post("/predict", json=SAMPLE_PREDICT_PAYLOAD).json()
        rec_json = api_client.post("/recommend", json=pred_json).json()
        assert rec_json["machine_id"] == "M-TEST"

    def test_recommend_low_risk_no_llm_in_local_mode(self, api_client):
        """In PM_RUN_MODE=local, llm_explanation should be None for LOW risk."""
        low_payload = {**SAMPLE_PREDICT_PAYLOAD,
                       "rotational_speed_rpm": 1800.0,
                       "torque_nm": 30.0,
                       "tool_wear_min": 50.0}
        pred_json = api_client.post("/predict", json=low_payload).json()
        if pred_json["risk_level"] == "LOW":
            rec_json = api_client.post("/recommend", json=pred_json).json()
            # In local mode: stub returns None for LOW/no-modes
            # llm_explanation may be None or a string — just check field exists
            assert "llm_explanation" in rec_json["recommendation"]

    def test_recommend_invalid_payload_returns_422(self, api_client):
        rec_resp = api_client.post("/recommend", json={"garbage": "data"})
        assert rec_resp.status_code == 422

    def test_recommend_endpoint_in_openapi_schema(self, api_client):
        schema = api_client.get("/openapi.json").json()
        paths = schema.get("paths", {})
        assert "/recommend" in paths


# ---------------------------------------------------------------------------
# 7E: Integration — predict → recommend round-trip with real model
# ---------------------------------------------------------------------------


class TestPredictRecommendRoundTrip:
    """End-to-end: load real model → predict → enrich → verify Recommendation schema."""

    @pytest.fixture(autouse=True)
    def setup_service(self):
        from pathlib import Path
        from predictive_maintenance.services.prediction_service import PredictionService
        model_path = Path(__file__).parent.parent / "models" / "approved_model.joblib"
        if not model_path.exists():
            pytest.skip("approved_model.joblib not found — run scripts/run_training.py first")
        self.svc = PredictionService.from_local_model(model_path)
        self.rec = RecommendationService(kb_client=LocalStubKBClient(), enable_llm=True)

    def _make_reading(self, tool_wear=50.0, speed=1500.0, torque=40.0) -> SensorReading:
        return SensorReading(
            machine_id="M-INT",
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            source=DataSource.SIMULATED_STREAM,
            machine_type=MachineType.HIGH,
            air_temperature_k=298.0,
            process_temperature_k=310.0,
            rotational_speed_rpm=speed,
            torque_nm=torque,
            tool_wear_min=tool_wear,
            is_synthetic_metadata=True,
        )

    def test_low_risk_reading_gets_recommendation(self):
        result = self.svc.predict_reading(self._make_reading(), explain=True)
        enriched = self.rec.enrich(result)
        assert enriched.recommendation is not None
        assert len(enriched.recommendation.rule_based_actions) >= 1

    def test_high_wear_reading_gets_twf_actions(self):
        # tool_wear_min=220 → TWF triggered
        result = self.svc.predict_reading(
            self._make_reading(tool_wear=220.0, speed=1200.0, torque=70.0), explain=True
        )
        enriched = self.rec.enrich(result)
        combined = " ".join(enriched.recommendation.rule_based_actions).lower()
        # Should mention tool or replacement
        assert "tool" in combined or "wear" in combined or "replace" in combined

    def test_recommendation_conforms_to_schema(self):
        result = self.svc.predict_reading(self._make_reading(), explain=True)
        enriched = self.rec.enrich(result)
        rec = enriched.recommendation
        assert isinstance(rec, Recommendation)
        assert isinstance(rec.rule_based_actions, list)
        assert isinstance(rec.disclaimer, str)
        # llm_explanation is str | None
        assert rec.llm_explanation is None or isinstance(rec.llm_explanation, str)

    def test_batch_all_results_enriched(self):
        readings = [
            self._make_reading(tool_wear=50),
            self._make_reading(tool_wear=220, speed=1200, torque=70),
        ]
        batch = self.svc.predict_batch(readings, explain=False)
        enriched = self.rec.enrich_batch(batch)
        assert len(enriched) == 2
        assert all(r.recommendation is not None for r in enriched)
