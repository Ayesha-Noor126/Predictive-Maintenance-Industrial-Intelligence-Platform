#!/usr/bin/env bash
# =============================================================================
# deploy_archive_consumer.sh
# Deploys pm-archive-consumer Lambda (Kinesis → raw S3 archival)
#
# Architecture: ULTRA-LIGHTWEIGHT (~100 KB zip).
#   - No ML, no pydantic, no inference
#   - Just: base64 decode + write JSONL to S3
#   - Only uses boto3 (already in Lambda runtime)
# =============================================================================
set -euo pipefail

FUNCTION_NAME="pm-archive-consumer"
REGION="us-east-1"
ACCOUNT_ID="299324001845"
ROLE_ARN="arn:aws:iam::${ACCOUNT_ID}:role/pm-lambda-archive-role"
S3_BUCKET="pm-data-lake-dev-20260"
S3_KEY="lambda/${FUNCTION_NAME}.zip"
BUILD_DIR="/tmp/build_archive_consumer"
ZIP_PATH="/tmp/${FUNCTION_NAME}.zip"

echo "============================================================"
echo "  Building pm-archive-consumer Lambda"
echo "  Region: $REGION  |  Bucket: $S3_BUCKET"
echo "============================================================"

# --- 1. Clean build directory ---
rm -rf "$BUILD_DIR" && mkdir -p "$BUILD_DIR"

cd "$BUILD_DIR"

# --- 2. No extra dependencies needed (boto3 is in the Lambda runtime) ---
echo "[1/3] No extra deps needed — archive consumer uses only stdlib + boto3 (runtime built-in)"

# --- 3. Copy the Lambda handler (rename to lambda_function.py) ---
echo "[2/3] Copying Lambda handler (archive_consumer.py → lambda_function.py)..."
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cp "${PROJECT_ROOT}/aws/lambda/archive_consumer.py" ./lambda_function.py

# --- 4. Package into zip ---
echo "[3/3] Creating zip..."
rm -f "$ZIP_PATH"
zip -r "$ZIP_PATH" . -x "*.pyc" -x "__pycache__/*" > /dev/null
ZIP_SIZE_MB=$(du -sh "$ZIP_PATH" | cut -f1)
echo "    Zip size: ${ZIP_SIZE_MB}  (should be < 100 KB)"

# --- 5. Upload zip to S3 ---
echo ""
echo "Uploading to s3://${S3_BUCKET}/${S3_KEY}..."
aws s3 cp "$ZIP_PATH" "s3://${S3_BUCKET}/${S3_KEY}" --region "$REGION"

# --- 6. Create or update Lambda function ---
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
    --timeout 120 \
    --memory-size 128 \
    --environment "Variables={S3_BUCKET_NAME=${S3_BUCKET}}" \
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
    --timeout 120 \
    --memory-size 128 \
    --handler "lambda_function.handler" \
    --environment "Variables={S3_BUCKET_NAME=${S3_BUCKET}}" \
    --region "$REGION" > /dev/null

  aws lambda wait function-updated-v2 --function-name "$FUNCTION_NAME" --region "$REGION"
fi

echo ""
echo "============================================================"
echo "  DONE: $FUNCTION_NAME deployed successfully"
echo "  Handler:  lambda_function.handler"
echo "  Memory:   128 MB  |  Timeout: 120s"
echo "  Env:      S3_BUCKET_NAME=$S3_BUCKET"
echo "  Archives: s3://$S3_BUCKET/raw/events/year=YYYY/month=MM/day=DD/"
echo "============================================================"

# --- 7. Verify deployment ---
aws lambda get-function-configuration \
  --function-name "$FUNCTION_NAME" \
  --region "$REGION" \
  --query '{State:State,Runtime:Runtime,Handler:Handler,MemorySize:MemorySize,Timeout:Timeout,Environment:Environment.Variables}'
