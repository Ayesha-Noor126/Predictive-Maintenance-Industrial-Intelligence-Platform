"""Reusable validation used by batch ingestion AND the Lambda stream consumer.

Design rule: invalid records are never silently dropped. Every failure is
returned as an ``InvalidRecord`` carrying the original payload and readable
error details, so callers can store it (e.g. a dead-letter / rejected zone in S3).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from pydantic import ValidationError

from predictive_maintenance.schemas.sensor_schema import SensorReading

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FieldError:
    """One validation problem, flattened from Pydantic's error structure."""

    field: str
    message: str
    error_type: str


@dataclass(frozen=True)
class InvalidRecord:
    """A record that failed validation, kept for audit and reprocessing."""

    raw: Any
    errors: list[FieldError]
    index: int | None = None  # position in the input batch, if applicable

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "raw": self.raw,
            "errors": [e.__dict__ for e in self.errors],
        }


@dataclass
class BatchValidationResult:
    valid: list[SensorReading] = field(default_factory=list)
    invalid: list[InvalidRecord] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.valid) + len(self.invalid)


def _flatten_errors(exc: ValidationError) -> list[FieldError]:
    return [
        FieldError(
            field=".".join(str(part) for part in err["loc"]) or "<record>",
            message=err["msg"],
            error_type=err["type"],
        )
        for err in exc.errors()
    ]


def validate_record(payload: Mapping[str, Any], index: int | None = None) -> SensorReading | InvalidRecord:
    """Validate one dict-like record against the common contract."""
    try:
        return SensorReading.model_validate(dict(payload))
    except ValidationError as exc:
        return InvalidRecord(raw=dict(payload), errors=_flatten_errors(exc), index=index)


def validate_json(message: str | bytes) -> SensorReading | InvalidRecord:
    """Validate one JSON message (e.g. a decoded Kinesis record body).

    Malformed JSON is reported as an ``InvalidRecord`` instead of raising, so a
    single bad event cannot crash a Lambda batch.
    """
    try:
        text = message.decode("utf-8") if isinstance(message, (bytes, bytearray)) else message
        payload = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raw = message.decode("utf-8", errors="replace") if isinstance(message, (bytes, bytearray)) else message
        return InvalidRecord(raw=raw, errors=[FieldError("<json>", f"Malformed JSON: {exc}", "json_invalid")])

    if not isinstance(payload, dict):
        return InvalidRecord(raw=payload, errors=[FieldError("<json>", "Top-level JSON value must be an object", "not_object")])
    return validate_record(payload)


def validate_batch(records: Iterable[Mapping[str, Any]]) -> BatchValidationResult:
    """Validate many records, separating valid from invalid. Nothing is dropped."""
    result = BatchValidationResult()
    for index, payload in enumerate(records):
        outcome = validate_record(payload, index=index)
        if isinstance(outcome, SensorReading):
            result.valid.append(outcome)
        else:
            result.invalid.append(outcome)
    logger.info("Validated %d records: %d valid, %d invalid", result.total, len(result.valid), len(result.invalid))
    return result
