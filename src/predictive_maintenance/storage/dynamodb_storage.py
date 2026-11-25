"""DynamoDB storage adapter and local mock for predictive maintenance prediction history.

Supports:
  - Storing PredictionResult records with automatic TTL expiration
  - Querying prediction history for individual machines (Partition Key: machine_id, Sort Key: timestamp)
  - Querying by risk level across all machines (GSI: RiskLevelIndex)
  - In-memory mock storage for local testing and development (zero AWS costs)
"""

from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from decimal import Decimal
from typing import Any

from predictive_maintenance.schemas.prediction_schema import PredictionResult, RiskLevel

logger = logging.getLogger(__name__)


def _to_dynamodb_item(prediction: PredictionResult, ttl_days: int = 90) -> dict[str, Any]:
    """Convert a PredictionResult model into a DynamoDB item dict with TTL."""
    # Decimal conversion is required by boto3 for numeric attributes
    item = json.loads(prediction.model_dump_json(), parse_float=Decimal)
    item["expires_at"] = int(time.time()) + (ttl_days * 86400)
    # Ensure risk_level string is explicit for GSI indexing
    item["risk_level"] = prediction.risk_level.value
    return item


class BasePredictionStorage(ABC):
    """Abstract interface for prediction history storage."""

    @abstractmethod
    def put_prediction(self, prediction: PredictionResult, ttl_days: int = 90) -> None:
        """Store a single prediction result."""

    @abstractmethod
    def get_machine_history(
        self,
        machine_id: str,
        limit: int = 50,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve prediction history for a specific machine."""

    @abstractmethod
    def get_predictions_by_risk(
        self,
        risk_level: RiskLevel | str,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Retrieve predictions matching a specific risk classification."""


class LocalMockDynamoDBStorage(BasePredictionStorage):
    """In-memory mock storage for local development and offline unit testing."""

    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def put_prediction(self, prediction: PredictionResult, ttl_days: int = 90) -> None:
        item = _to_dynamodb_item(prediction, ttl_days=ttl_days)
        self.items.append(item)
        logger.debug("LocalMockDynamoDB: stored prediction for machine=%s", prediction.machine_id)

    def get_machine_history(
        self,
        machine_id: str,
        limit: int = 50,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> list[dict[str, Any]]:
        matched = [
            item for item in self.items
            if item.get("machine_id") == machine_id
        ]
        if start_time:
            matched = [item for item in matched if item.get("timestamp", "") >= start_time]
        if end_time:
            matched = [item for item in matched if item.get("timestamp", "") <= end_time]

        # Sort descending by timestamp
        matched.sort(key=lambda x: str(x.get("timestamp", "")), reverse=True)
        return matched[:limit]

    def get_predictions_by_risk(
        self,
        risk_level: RiskLevel | str,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        risk_str = risk_level.value if isinstance(risk_level, RiskLevel) else str(risk_level)
        matched = [
            item for item in self.items
            if item.get("risk_level") == risk_str
        ]
        matched.sort(key=lambda x: str(x.get("timestamp", "")), reverse=True)
        return matched[:limit]


class DynamoDBPredictionStorage(BasePredictionStorage):
    """Amazon DynamoDB adapter for prediction history."""

    def __init__(
        self,
        table_name: str = "pm-predictions",
        region_name: str = "us-east-1",
        dynamodb_resource: Any | None = None,
    ) -> None:
        import boto3

        self.table_name = table_name
        self.region_name = region_name
        self._dynamodb = dynamodb_resource or boto3.resource("dynamodb", region_name=region_name)
        self._table = self._dynamodb.Table(table_name)

    def put_prediction(self, prediction: PredictionResult, ttl_days: int = 90) -> None:
        """Store a single prediction result in DynamoDB."""
        item = _to_dynamodb_item(prediction, ttl_days=ttl_days)
        try:
            self._table.put_item(Item=item)
            logger.debug("DynamoDB put_item: machine=%s, risk=%s", prediction.machine_id, prediction.risk_level)
        except Exception as exc:
            logger.error("Failed to put prediction item in DynamoDB: %s", exc)
            raise

    def get_machine_history(
        self,
        machine_id: str,
        limit: int = 50,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query time-series prediction history for a single machine."""
        from boto3.dynamodb.conditions import Key

        key_condition = Key("machine_id").eq(machine_id)
        if start_time and end_time:
            key_condition = key_condition & Key("timestamp").between(start_time, end_time)
        elif start_time:
            key_condition = key_condition & Key("timestamp").gte(start_time)
        elif end_time:
            key_condition = key_condition & Key("timestamp").lte(end_time)

        response = self._table.query(
            KeyConditionExpression=key_condition,
            ScanIndexForward=False,  # latest first
            Limit=limit,
        )
        return response.get("Items", [])

    def get_predictions_by_risk(
        self,
        risk_level: RiskLevel | str,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Query predictions by risk classification using Global Secondary Index."""
        from boto3.dynamodb.conditions import Key

        risk_str = risk_level.value if isinstance(risk_level, RiskLevel) else str(risk_level)
        response = self._table.query(
            IndexName="RiskLevelIndex",
            KeyConditionExpression=Key("risk_level").eq(risk_str),
            ScanIndexForward=False,  # latest first
            Limit=limit,
        )
        return response.get("Items", [])
