"""Kinesis producer for streaming sensor telemetry to Amazon Kinesis Data Streams.

Includes:
  - Boto3 Kinesis client integration with partition keys based on machine_id
  - Local in-memory mock Kinesis stream for offline testing (no AWS costs)
  - Exponential backoff retries and structured logging
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from botocore.exceptions import ClientError

from predictive_maintenance.schemas.sensor_schema import SensorReading

logger = logging.getLogger(__name__)


class KinesisStreamSink:
    """Interface for publishing events to a stream sink."""

    def put_record(self, reading: SensorReading) -> dict[str, Any]:
        """Publish a single sensor reading."""
        raise NotImplementedError

    def put_records_batch(self, readings: list[SensorReading]) -> list[dict[str, Any]]:
        """Publish a batch of sensor readings."""
        raise NotImplementedError


class LocalMockKinesisStream(KinesisStreamSink):
    """Local in-memory Kinesis stream queue for offline development."""

    def __init__(self, stream_name: str = "local-sensor-stream") -> None:
        self.stream_name = stream_name
        self.events: list[dict[str, Any]] = []

    def put_record(self, reading: SensorReading) -> dict[str, Any]:
        data_json = reading.model_dump_json()
        record = {
            "SequenceNumber": str(len(self.events) + 1),
            "PartitionKey": reading.machine_id,
            "Data": data_json,
            "StreamName": self.stream_name,
        }
        self.events.append(record)
        logger.debug("MockKinesis put_record machine_id=%s, seq=%s", reading.machine_id, record["SequenceNumber"])
        return {"SequenceNumber": record["SequenceNumber"], "ShardId": "shardId-000000000000"}

    def put_records_batch(self, readings: list[SensorReading]) -> list[dict[str, Any]]:
        return [self.put_record(r) for r in readings]

    def consume_all(self) -> list[dict[str, Any]]:
        """Drain all buffered records from mock stream."""
        records = list(self.events)
        self.events.clear()
        return records


class KinesisProducer(KinesisStreamSink):
    """Publishes validated sensor telemetry to Amazon Kinesis Data Streams."""

    def __init__(
        self,
        stream_name: str,
        kinesis_client: Any | None = None,
        max_retries: int = 3,
        backoff_seconds: float = 0.5,
    ) -> None:
        import boto3

        self.stream_name = stream_name
        self.kinesis = kinesis_client or boto3.client("kinesis")
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds

    def put_record(self, reading: SensorReading) -> dict[str, Any]:
        """Publish a single SensorReading to Kinesis using machine_id as partition key."""
        payload_bytes = reading.model_dump_json().encode("utf-8")
        partition_key = reading.machine_id

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.kinesis.put_record(
                    StreamName=self.stream_name,
                    Data=payload_bytes,
                    PartitionKey=partition_key,
                )
                logger.debug(
                    "Published to Kinesis: stream=%s, machine=%s, seq=%s",
                    self.stream_name,
                    partition_key,
                    response.get("SequenceNumber"),
                )
                return response
            except ClientError as exc:
                logger.warning(
                    "Failed to put record (attempt %d/%d): %s",
                    attempt,
                    self.max_retries,
                    exc,
                )
                if attempt == self.max_retries:
                    raise
                time.sleep(self.backoff_seconds * (2 ** (attempt - 1)))

        return {}

    def put_records_batch(self, readings: list[SensorReading]) -> list[dict[str, Any]]:
        """Publish batch of records to Kinesis using PutRecords API."""
        if not readings:
            return []

        entries = [
            {
                "Data": r.model_dump_json().encode("utf-8"),
                "PartitionKey": r.machine_id,
            }
            for r in readings
        ]

        response = self.kinesis.put_records(
            StreamName=self.stream_name,
            Records=entries,
        )
        logger.info(
            "Batch published %d records to %s. FailedRecordCount: %d",
            len(entries),
            self.stream_name,
            response.get("FailedRecordCount", 0),
        )
        return response.get("Records", [])
