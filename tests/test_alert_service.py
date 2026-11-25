"""Unit tests for AlertService notifications and cooldown deduplication."""

import pytest
from datetime import datetime, timezone
from unittest.mock import MagicMock

from predictive_maintenance.schemas.prediction_schema import (
    FailureMode,
    PredictionResult,
    Recommendation,
    RiskLevel,
)
from predictive_maintenance.schemas.sensor_schema import DataSource
from predictive_maintenance.services.alert_service import (
    AlertPayload,
    AlertService,
    LocalMockAlertService,
)


@pytest.fixture
def high_risk_prediction():
    return PredictionResult(
        machine_id="MACHINE_001",
        timestamp=datetime(2026, 11, 25, 14, 0, 0, tzinfo=timezone.utc),
        source=DataSource.SIMULATED_STREAM,
        failure_probability=0.92,
        risk_level=RiskLevel.HIGH,
        possible_failure_modes=[FailureMode.TWF, FailureMode.HDF],
        recommendation=Recommendation(
            rule_based_actions=["Replace cutting tool immediately", "Inspect cooling subsystem"]
        ),
    )


@pytest.fixture
def low_risk_prediction():
    return PredictionResult(
        machine_id="MACHINE_001",
        timestamp=datetime(2026, 11, 25, 14, 0, 0, tzinfo=timezone.utc),
        source=DataSource.SIMULATED_STREAM,
        failure_probability=0.04,
        risk_level=RiskLevel.LOW,
    )


def test_alert_payload_formatting(high_risk_prediction):
    payload = AlertPayload(high_risk_prediction)
    subject = payload.to_subject()
    message = payload.to_message()

    assert "URGENT" in subject
    assert "MACHINE_001" in subject
    assert "92.0%" in message
    assert "TWF" in message
    assert "Replace cutting tool immediately" in message


def test_alert_service_evaluation(high_risk_prediction, low_risk_prediction):
    service = LocalMockAlertService(cooldown_seconds=300.0)

    # Low risk does not trigger alert
    assert service.is_alert_worthy(low_risk_prediction) is False
    assert service.evaluate_and_alert(low_risk_prediction) is False
    assert len(service.dispatched_alerts) == 0

    # High risk triggers alert
    assert service.is_alert_worthy(high_risk_prediction) is True
    assert service.evaluate_and_alert(high_risk_prediction, current_time=1000.0) is True
    assert len(service.dispatched_alerts) == 1


def test_alert_cooldown_deduplication(high_risk_prediction):
    service = LocalMockAlertService(cooldown_seconds=300.0)

    # 1. First alert at t=1000.0 -> sent
    sent_1 = service.evaluate_and_alert(high_risk_prediction, current_time=1000.0)
    assert sent_1 is True
    assert len(service.dispatched_alerts) == 1

    # 2. Second alert at t=1050.0 (50s later, within 300s cooldown) -> suppressed
    sent_2 = service.evaluate_and_alert(high_risk_prediction, current_time=1050.0)
    assert sent_2 is False
    assert len(service.dispatched_alerts) == 1

    # 3. Third alert at t=1301.0 (301s later, cooldown expired) -> sent
    sent_3 = service.evaluate_and_alert(high_risk_prediction, current_time=1301.0)
    assert sent_3 is True
    assert len(service.dispatched_alerts) == 2


def test_sns_dispatch_mocked(high_risk_prediction):
    mock_sns = MagicMock()
    service = AlertService(
        topic_arn="arn:aws:sns:us-east-1:123456789012:pm-alerts",
        sns_client=mock_sns,
        cooldown_seconds=60.0,
    )

    alert_sent = service.evaluate_and_alert(high_risk_prediction, current_time=500.0)
    assert alert_sent is True
    mock_sns.publish.assert_called_once()
    call_kwargs = mock_sns.publish.call_args[1]
    assert call_kwargs["TopicArn"] == "arn:aws:sns:us-east-1:123456789012:pm-alerts"
    assert "MACHINE_001" in call_kwargs["Subject"]
