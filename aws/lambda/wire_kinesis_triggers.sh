#!/usr/bin/env bash
# =============================================================================
# wire_kinesis_triggers.sh
# Creates Kinesis Event Source Mappings (ESMs) for both Lambda consumers.
# Run AFTER both Lambda functions are deployed.
#
# Both consumers read from pm-sensor-stream independently:
#   pm-stream-consumer  → batch 10, bisect on error, ReportBatchItemFailures
#   pm-archive-consumer → batch 100, archive raw JSONL to S3
# =============================================================================
set -euo pipefail

REGION="us-east-1"
ACCOUNT_ID="299324001845"
STREAM_ARN="arn:aws:kinesis:${REGION}:${ACCOUNT_ID}:stream/pm-sensor-stream"

echo "============================================================"
echo "  Wiring Kinesis Triggers"
echo "  Stream: pm-sensor-stream"
echo "============================================================"

# ---- Helper: check if ESM already exists for a function ----
esm_exists() {
  local fn_name="$1"
  aws lambda list-event-source-mappings \
    --function-name "$fn_name" \
    --event-source-arn "$STREAM_ARN" \
    --region "$REGION" \
    --query 'EventSourceMappings[0].UUID' \
    --output text 2>/dev/null | grep -v "None" | grep -v "^$"
}

# ============================================================
# 1. ESM for pm-stream-consumer
# ============================================================
echo ""
echo "[1/2] pm-stream-consumer ESM..."

EXISTING_UUID=$(esm_exists "pm-stream-consumer" || true)
if [ -n "$EXISTING_UUID" ]; then
  echo "  ESM already exists: $EXISTING_UUID (skipping)"
else
  UUID=$(aws lambda create-event-source-mapping \
    --function-name "pm-stream-consumer" \
    --event-source-arn "$STREAM_ARN" \
    --starting-position LATEST \
    --batch-size 10 \
    --maximum-batching-window-in-seconds 5 \
    --bisect-batch-on-function-error \
    --function-response-types ReportBatchItemFailures \
    --region "$REGION" \
    --query 'UUID' --output text)
  echo "  Created ESM: $UUID"
fi

# ============================================================
# 2. ESM for pm-archive-consumer
# ============================================================
echo ""
echo "[2/2] pm-archive-consumer ESM..."

EXISTING_UUID=$(esm_exists "pm-archive-consumer" || true)
if [ -n "$EXISTING_UUID" ]; then
  echo "  ESM already exists: $EXISTING_UUID (skipping)"
else
  UUID=$(aws lambda create-event-source-mapping \
    --function-name "pm-archive-consumer" \
    --event-source-arn "$STREAM_ARN" \
    --starting-position LATEST \
    --batch-size 100 \
    --maximum-batching-window-in-seconds 10 \
    --region "$REGION" \
    --query 'UUID' --output text)
  echo "  Created ESM: $UUID"
fi

# ============================================================
# 3. Verify both ESMs
# ============================================================
echo ""
echo "============================================================"
echo "  Verifying all event source mappings on pm-sensor-stream:"
echo "============================================================"
aws lambda list-event-source-mappings \
  --event-source-arn "$STREAM_ARN" \
  --region "$REGION" \
  --query 'EventSourceMappings[*].{Function:FunctionArn,State:State,BatchSize:BatchSize,UUID:UUID}' \
  --output table
