"""AWS Lambda Consumer: Kinesis Stream Processor for Real-Time Inference.

Processes sensor readings from Amazon Kinesis Data Streams:
  1. Decodes incoming base64 record payloads
  2. Validates against common Pydantic v2 SensorReading schema
  3. Applies shared feature transformations (Phase 3 compute_features)
  4. Invokes pm-maintenance-inference Lambda via Function URL (Phase 4/5 PredictionService)
  5. Implements partial batch failure reporting (bisect_batch_on_function_error)

Architecture note: inference is delegated to pm-maintenance-inference via HTTP
so this zip stays lightweight (~1 MB) with no ML dependencies required here.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import time
from decimal import Decimal
from typing import Any

from predictive_maintenance.schemas.prediction_schema import PredictionResult
from predictive_maintenance.schemas.sensor_schema import SensorReading
from predictive_maintenance.schemas.validation import InvalidRecord, validate_json
from predictive_maintenance.services.alert_service import AlertService
from predictive_maintenance.services.prediction_service import PredictionService

logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Global cached prediction service, alert service, and DynamoDB table across Lambda warm invocations
_service: PredictionService | None = None
_alert_service: AlertService | None = None
_dynamo_table: Any | None = None


def get_alert_service() -> AlertService:
    """Return cached AlertService instance with cooldown deduplication."""
    global _alert_service
    if _alert_service is None:
        sns_topic_arn = os.environ.get("SNS_TOPIC_ARN")
        cooldown = float(os.environ.get("ALERT_COOLDOWN_SECONDS", "300.0"))
        _alert_service = AlertService(topic_arn=sns_topic_arn, cooldown_seconds=cooldown)
    return _alert_service


def get_dynamo_table() -> Any | None:
    """Return cached DynamoDB Table resource if DYNAMODB_TABLE is configured."""
    global _dynamo_table
    if _dynamo_table is None:
        table_name = os.environ.get("DYNAMODB_TABLE")
        if table_name:
            import boto3

            region = os.environ.get("AWS_REGION", "us-east-1")
            dynamodb = boto3.resource("dynamodb", region_name=region)
            _dynamo_table = dynamodb.Table(table_name)
    return _dynamo_table


def save_prediction_to_dynamodb(result: PredictionResult, ttl_days: int = 90) -> None:
    """Persist prediction result to DynamoDB with TTL expiration."""
    table = get_dynamo_table()
    if table is None:
        return

    try:
        # Convert float to Decimal for DynamoDB resource compatibility
        item = json.loads(result.model_dump_json(), parse_float=Decimal)
        item["expires_at"] = int(time.time()) + (ttl_days * 86400)
        table.put_item(Item=item)
        logger.debug("Saved prediction to DynamoDB: machine=%s", result.machine_id)
    except Exception as exc:
        logger.warning("Failed to save prediction to DynamoDB: %s", exc)


def get_service() -> PredictionService:
    """Return a cached PredictionService instance across Lambda invocations.

    If LAMBDA_INFERENCE_URL is configured, delegates to the remote inference Lambda URL.
    Otherwise, loads the local model from MODEL_PATH (defaults to models/approved_model.joblib).
    """
    global _service
    if _service is None:
        inference_url = os.environ.get("LAMBDA_INFERENCE_URL")
        if inference_url:
            logger.info("Initializing PredictionService via Lambda URL: %s", inference_url[:60])
            _service = PredictionService.from_lambda_url(inference_url)
        else:
            model_path = os.environ.get("MODEL_PATH", "models/approved_model.joblib")
            logger.info("Initializing PredictionService from local model: %s", model_path)
            _service = PredictionService.from_local_model(model_path)
    return _service


def process_record(data_bytes: bytes, service: PredictionService) -> PredictionResult | InvalidRecord:
    """Validate and run inference on a single raw stream record."""
    validated = validate_json(data_bytes)
    if isinstance(validated, InvalidRecord):
        logger.warning("Record failed validation: %s", validated.errors)
        return validated

    # Run inference and SHAP explanations using unified service
    return service.predict_reading(validated, explain=True)


def handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """AWS Lambda entry point for Kinesis stream event source mapping.

    Implements AWS Kinesis partial batch response:
    https://docs.aws.amazon.com/lambda/latest/dg/with-kinesis.html#services-kinesis-batchfailurereporting
    """
    records = event.get("Records", [])
    logger.info("Received %d records from Kinesis stream", len(records))

    service = get_service()
    predictions: list[dict[str, Any]] = []
    batch_item_failures: list[dict[str, str]] = []

    for record in records:
        seq_num = record.get("kinesis", {}).get("sequenceNumber", "")
        raw_b64 = record.get("kinesis", {}).get("data", "")

        try:
            # Base64 decode Kinesis payload
            data_bytes = base64.b64decode(raw_b64)
            result = process_record(data_bytes, service)

            if isinstance(result, PredictionResult):
                predictions.append(result.model_dump(mode="json"))
                save_prediction_to_dynamodb(result)
                alert_service = get_alert_service()
                alert_service.evaluate_and_alert(result)
                logger.info(
                    "Prediction: machine=%s, prob=%.4f, risk=%s, modes=%s",
                    result.machine_id,
                    result.failure_probability,
                    result.risk_level.value,
                    [m.value for m in result.possible_failure_modes],
                )
            else:
                # Invalid record is logged and dead-lettered, not failed (to avoid blocking shard)
                logger.warning("Dead-lettered record: seq=%s, errors=%s", seq_num, result.errors)

        except Exception as exc:
            logger.error("Error processing record seq=%s: %s", seq_num, exc, exc_info=True)
            batch_item_failures.append({"itemIdentifier": seq_num})

    return {
        "statusCode": 200,
        "processed_count": len(predictions),
        "batchItemFailures": batch_item_failures,
        "predictions": predictions,
    }
