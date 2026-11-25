"""Unit tests for DynamoDB prediction storage adapter and local mock."""

import pytest
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import MagicMock

from predictive_maintenance.schemas.prediction_schema import (
    FailureMode,
    FeatureContribution,
    PredictionResult,
    Recommendation,
    RiskLevel,
)
from predictive_maintenance.schemas.sensor_schema import DataSource
from predictive_maintenance.storage.dynamodb_storage import (
    DynamoDBPredictionStorage,
    LocalMockDynamoDBStorage,
    _to_dynamodb_item,
)


@pytest.fixture
def sample_prediction():
    return PredictionResult(
        machine_id="MACHINE_001",
        timestamp=datetime(2026, 11, 25, 14, 0, 0, tzinfo=timezone.utc),
        source=DataSource.SIMULATED_STREAM,
        failure_probability=0.88,
        risk_level=RiskLevel.HIGH,
        possible_failure_modes=[FailureMode.TWF, FailureMode.OSF],
        top_contributing_features=[
            FeatureContribution(feature="tool_wear_min", contribution=0.45)
        ],
        recommendation=Recommendation(
            rule_based_actions=["Inspect cutting tool for critical wear."]
        ),
    )


def test_to_dynamodb_item(sample_prediction):
    item = _to_dynamodb_item(sample_prediction, ttl_days=30)
    assert item["machine_id"] == "MACHINE_001"
    assert item["risk_level"] == "HIGH"
    assert isinstance(item["failure_probability"], Decimal)
    assert "expires_at" in item
    assert item["possible_failure_modes"] == ["TWF", "OSF"]


def test_local_mock_dynamodb_storage(sample_prediction):
    storage = LocalMockDynamoDBStorage()
    storage.put_prediction(sample_prediction)

    # 1. Query by machine_id
    history = storage.get_machine_history("MACHINE_001")
    assert len(history) == 1
    assert history[0]["machine_id"] == "MACHINE_001"
    assert history[0]["risk_level"] == "HIGH"

    # 2. Query other machine returns empty
    assert len(storage.get_machine_history("MACHINE_999")) == 0

    # 3. Query GSI by risk level
    high_risk = storage.get_predictions_by_risk(RiskLevel.HIGH)
    assert len(high_risk) == 1

    low_risk = storage.get_predictions_by_risk(RiskLevel.LOW)
    assert len(low_risk) == 0


def test_dynamodb_prediction_storage_mocked(sample_prediction):
    mock_dynamo = MagicMock()
    mock_table = MagicMock()
    mock_dynamo.Table.return_value = mock_table

    storage = DynamoDBPredictionStorage(
        table_name="pm-predictions",
        dynamodb_resource=mock_dynamo,
    )

    # Test put_prediction
    storage.put_prediction(sample_prediction)
    mock_table.put_item.assert_called_once()

    # Test get_machine_history
    mock_table.query.return_value = {"Items": [{"machine_id": "MACHINE_001"}]}
    items = storage.get_machine_history("MACHINE_001")
    assert len(items) == 1
    mock_table.query.assert_called()

    # Test get_predictions_by_risk
    storage.get_predictions_by_risk(RiskLevel.HIGH)
    assert mock_table.query.call_args[1]["IndexName"] == "RiskLevelIndex"
