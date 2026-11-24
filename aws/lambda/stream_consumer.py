"""AWS Lambda Consumer: Kinesis Stream Processor for Real-Time Inference.

Processes sensor readings from Amazon Kinesis Data Streams:
  1. Decodes incoming base64 record payloads
  2. Validates against common Pydantic v2 SensorReading schema
  3. Applies shared feature transformations (Phase 3 compute_features)
  4. Invokes ML model inference & SHAP explanations (Phase 4/5 PredictionService)
  5. Implements partial batch failure reporting (bisect_batch_on_function_error)
"""

from __future__ import annotations

import base64
import json
import logging
import os
from typing import Any

from predictive_maintenance.schemas.prediction_schema import PredictionResult
from predictive_maintenance.schemas.sensor_schema import SensorReading
from predictive_maintenance.schemas.validation import InvalidRecord, validate_json
from predictive_maintenance.services.prediction_service import PredictionService

logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Global cached prediction service instance across Lambda warm invocations
_service: PredictionService | None = None


def get_service() -> PredictionService:
    global _service
    if _service is None:
        model_path = os.environ.get("MODEL_PATH", "models/approved_model.joblib")
        logger.info("Initializing PredictionService in Lambda from %s", model_path)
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
