#!/usr/bin/env bash
# =============================================================================
# deploy_stream_consumer.sh
# Deploys pm-stream-consumer Lambda (Kinesis → inference via Lambda URL)
# 
# Architecture: This Lambda is LIGHTWEIGHT (~1-2 MB zip).
#   - No ML dependencies bundled here
#   - Delegates inference to pm-maintenance-inference via Function URL (HTTP)
#   - Only needs: predictive_maintenance package + pydantic + httpx + boto3
# =============================================================================
set -euo pipefail

FUNCTION_NAME="pm-stream-consumer"
REGION="us-east-1"
ACCOUNT_ID="299324001845"
ROLE_ARN="arn:aws:iam::${ACCOUNT_ID}:role/pm-lambda-predict-role"
S3_BUCKET="pm-data-lake-dev-20260"
S3_KEY="lambda/${FUNCTION_NAME}.zip"
INFERENCE_URL="https://gtnygpj5rzrbnieakfeykt76qq0iiirx.lambda-url.us-east-1.on.aws/"
BUILD_DIR="/tmp/build_stream_consumer"
ZIP_PATH="/tmp/${FUNCTION_NAME}.zip"

echo "============================================================"
echo "  Building pm-stream-consumer Lambda"
echo "  Region: $REGION  |  Bucket: $S3_BUCKET"
echo "============================================================"

# --- 1. Clean build directory ---
rm -rf "$BUILD_DIR" && mkdir -p "$BUILD_DIR"

cd "$BUILD_DIR"

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PIP_BIN="${PROJECT_ROOT}/.venv/bin/pip"
if [ ! -f "$PIP_BIN" ]; then
  PIP_BIN="pip"
fi

# --- 2. Install dependencies needed ---
# numpy, pandas: needed for feature transforms
# httpx: HTTP client to call pm-maintenance-inference Function URL
# pydantic: schema validation (SensorReading, PredictionResult)
echo "[1/4] Installing Python dependencies using ${PIP_BIN}..."
"$PIP_BIN" install \
  --only-binary=:all: \
  --platform manylinux2014_x86_64 \
  --implementation cp \
  --python-version 3.12 \
  --target . \
  --quiet \
  --no-cache-dir \
  numpy==1.26.4 pandas==2.2.2 pydantic httpx pytz python-dateutil

find . -type d \( -name "tests" -o -name "test" -o -name "*.dist-info" \) -exec rm -rf {} + 2>/dev/null || true
find . -name "*.pyc" -delete

# --- 3. Copy the predictive_maintenance package (validation, schemas, service) ---
echo "[2/4] Copying predictive_maintenance package..."
cp -r "${PROJECT_ROOT}/src/predictive_maintenance" ./predictive_maintenance

# --- 4. Copy the Lambda handler ---
echo "[3/4] Copying Lambda handler (stream_consumer.py → lambda_function.py)..."
cp "${PROJECT_ROOT}/aws/lambda/stream_consumer.py" ./lambda_function.py

# --- 5. Package into zip ---
echo "[4/4] Creating zip..."
rm -f "$ZIP_PATH"
zip -r "$ZIP_PATH" . -x "*.pyc" -x "__pycache__/*" -x "*.dist-info/*" -x "*.egg-info/*" > /dev/null
ZIP_SIZE_MB=$(du -sh "$ZIP_PATH" | cut -f1)
echo "    Zip size: ${ZIP_SIZE_MB}  (should be < 20 MB)"

# --- 6. Upload zip to S3 ---
echo ""
echo "Uploading to s3://${S3_BUCKET}/${S3_KEY}..."
aws s3 cp "$ZIP_PATH" "s3://${S3_BUCKET}/${S3_KEY}" --region "$REGION"

# --- 7. Create or update Lambda function ---
echo ""
EXISTING=$(aws lambda get-function --function-name "$FUNCTION_NAME" --region "$REGION" 2>&1 || true)

if echo "$EXISTING" | grep -q "ResourceNotFoundException"; then
  echo "Creating new Lambda function: $FUNCTION_NAME ..."
  aws lambda create-function \
    --function-name "$FUNCTION_NAME" \
    --runtime python3.12 \
    --role "$ROLE_ARN" \
    --handler "lambda_function.handler" \
    --code "S3Bucket=${S3_BUCKET},S3Key=${S3_KEY}" \
    --timeout 60 \
    --memory-size 256 \
    --environment "Variables={LAMBDA_INFERENCE_URL=${INFERENCE_URL},S3_BUCKET_NAME=${S3_BUCKET},AWS_ACCOUNT_ID=${ACCOUNT_ID}}" \
    --region "$REGION"

  echo "Waiting for function to become active..."
  aws lambda wait function-active-v2 --function-name "$FUNCTION_NAME" --region "$REGION"
else
  echo "Updating existing Lambda function: $FUNCTION_NAME ..."
  aws lambda update-function-code \
    --function-name "$FUNCTION_NAME" \
    --s3-bucket "$S3_BUCKET" \
    --s3-key "$S3_KEY" \
    --region "$REGION" > /dev/null

  echo "Waiting for code update..."
  aws lambda wait function-updated-v2 --function-name "$FUNCTION_NAME" --region "$REGION"

  aws lambda update-function-configuration \
    --function-name "$FUNCTION_NAME" \
    --timeout 60 \
    --memory-size 256 \
    --handler "lambda_function.handler" \
    --environment "Variables={LAMBDA_INFERENCE_URL=${INFERENCE_URL},S3_BUCKET_NAME=${S3_BUCKET},DYNAMODB_TABLE=pm-predictions,SNS_TOPIC_ARN=arn:aws:sns:${REGION}:${ACCOUNT_ID}:pm-alerts,ALERT_COOLDOWN_SECONDS=300}" \
    --region "$REGION" > /dev/null

  aws lambda wait function-updated-v2 --function-name "$FUNCTION_NAME" --region "$REGION"
fi

echo ""
echo "============================================================"
echo "  DONE: $FUNCTION_NAME deployed successfully"
echo "  Handler:  lambda_function.handler"
echo "  Memory:   256 MB  |  Timeout: 60s"
echo "  Env:      LAMBDA_INFERENCE_URL=$INFERENCE_URL"
echo "============================================================"

# --- 8. Verify deployment ---
aws lambda get-function-configuration \
  --function-name "$FUNCTION_NAME" \
  --region "$REGION" \
  --query '{State:State,Runtime:Runtime,Handler:Handler,MemorySize:MemorySize,Timeout:Timeout,Environment:Environment.Variables}'
