"""AWS Lambda Consumer: Independent Stream Archival to Amazon S3.

Consumes sensor events from Kinesis Data Streams and writes them directly
to the S3 Raw Events lake:
  s3://<bucket>/raw/events/year=YYYY/month=MM/day=DD/events-<seq>.jsonl

Ensures raw streaming events are preserved in the data lake without
blocking real-time model scoring.
"""

from __future__ import annotations

import base64
import json
import logging
import os
from datetime import datetime, timezone
from io import BytesIO
from typing import Any

logger = logging.getLogger()
logger.setLevel(logging.INFO)


def handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """Lambda entry point for Kinesis archival."""
    import boto3

    records = event.get("Records", [])
    if not records:
        return {"statusCode": 200, "archived_count": 0}

    bucket_name = os.environ.get("S3_BUCKET_NAME", "pm-data-lake-dev-20260")
    s3 = boto3.client("s3")

    now = datetime.now(timezone.utc)
    date_prefix = now.strftime("raw/events/year=%Y/month=%m/day=%d")
    first_seq = records[0].get("kinesis", {}).get("sequenceNumber", "0")
    key = f"{date_prefix}/events-{now.strftime('%H%M%S')}-{first_seq[:8]}.jsonl"

    buffer = BytesIO()
    count = 0
    for record in records:
        raw_b64 = record.get("kinesis", {}).get("data", "")
        try:
            line_bytes = base64.b64decode(raw_b64)
            buffer.write(line_bytes + b"\n")
            count += 1
        except Exception as exc:
            logger.warning("Failed to decode record for archival: %s", exc)

    if count > 0:
        buffer.seek(0)
        logger.info("Uploading %d archived events to s3://%s/%s", count, bucket_name, key)
        s3.put_object(Bucket=bucket_name, Key=key, Body=buffer.getvalue())

    return {
        "statusCode": 200,
        "archived_count": count,
        "s3_uri": f"s3://{bucket_name}/{key}",
    }
