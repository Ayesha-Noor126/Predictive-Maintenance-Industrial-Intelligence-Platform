#!/usr/bin/env bash
# =============================================================================
# deploy_inference_lambda.sh
#
# Replaces the failed SageMaker endpoint with an AWS Lambda function + Function URL:
#   Function name: pm-maintenance-inference
#   Runtime: Python 3.12 (self-contained, fits Lambda uncompressed limits)
#   Auth: NONE (Public HTTPS Function URL)
# =============================================================================

set -euo pipefail

REGION="us-east-1"
BUCKET="pm-data-lake-dev-20260"
FUNCTION_NAME="pm-maintenance-inference"
STAGING_DIR="/tmp/pm-inference-staging"
ZIP_PATH="/tmp/pm-maintenance-inference.zip"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text --region "${REGION}")
ROLE_ARN="arn:aws:iam::${ACCOUNT_ID}:role/pm-lambda-predict-role"

echo "=== 1. Cleaning up any old/failed SageMaker resources ==="
aws sagemaker delete-endpoint --endpoint-name pm-maintenance-endpoint --region "${REGION}" 2>/dev/null || true
aws sagemaker delete-endpoint-config --endpoint-config-name pm-maintenance-endpoint-config --region "${REGION}" 2>/dev/null || true
aws sagemaker delete-model --model-name pm-maintenance-model --region "${REGION}" 2>/dev/null || true
echo "SageMaker cleanup checked."

echo "=== 2. Staging standalone Lambda package ==="
rm -rf "${STAGING_DIR}" "${ZIP_PATH}"
mkdir -p "${STAGING_DIR}"

# Copy handler, model artifact, and predictive_maintenance package
cp "${PROJECT_ROOT}/aws/lambda/inference_lambda.py" "${STAGING_DIR}/lambda_function.py"
cp "${PROJECT_ROOT}/models/approved_model.joblib" "${STAGING_DIR}/approved_model.joblib"
cp -r "${PROJECT_ROOT}/src/predictive_maintenance" "${STAGING_DIR}/"

# Install wheels directly into staging
echo "Installing dependencies (numpy, scipy, scikit-learn, pandas, joblib, pytz, python-dateutil, threadpoolctl)..."
"${PROJECT_ROOT}/.venv/bin/pip" install \
  --only-binary=:all: \
  --platform manylinux2014_x86_64 \
  --implementation cp \
  --python-version 3.12 \
  --target "${STAGING_DIR}" \
  numpy==1.26.4 scipy==1.13.0 scikit-learn==1.4.2 pandas==2.2.2 joblib==1.4.2 pytz python-dateutil threadpoolctl \
  --no-deps > /dev/null

echo "Pruning unneeded test files to fit uncompressed limit..."
find "${STAGING_DIR}" -type d \( -name "tests" -o -name "test" -o -name "*.dist-info" \) -exec rm -rf {} + 2>/dev/null || true
find "${STAGING_DIR}" -name "*.pyc" -delete

UNCOMPRESSED_BYTES=$(du -sb "${STAGING_DIR}" | cut -f1)
echo "Uncompressed package size: ${UNCOMPRESSED_BYTES} bytes (Max: 262144000 bytes)"

echo "=== 3. Zipping deployment package ==="
cd "${STAGING_DIR}"
zip -q -r "${ZIP_PATH}" .
echo "Zipped package built: $(du -sh ${ZIP_PATH} | cut -f1)"

echo "=== 4. Uploading package to S3 ==="
aws s3 cp "${ZIP_PATH}" "s3://${BUCKET}/lambda/${FUNCTION_NAME}.zip" --region "${REGION}"

echo "=== 5. Creating or Updating Lambda function ==="
if aws lambda get-function --function-name "${FUNCTION_NAME}" --region "${REGION}" 2>/dev/null; then
    echo "Updating existing Lambda function code..."
    aws lambda update-function-code \
      --function-name "${FUNCTION_NAME}" \
      --s3-bucket "${BUCKET}" \
      --s3-key "lambda/${FUNCTION_NAME}.zip" \
      --region "${REGION}" > /dev/null
    
    aws lambda update-function-configuration \
      --function-name "${FUNCTION_NAME}" \
      --role "${ROLE_ARN}" \
      --runtime python3.12 \
      --handler lambda_function.lambda_handler \
      --memory-size 1024 \
      --timeout 30 \
      --environment "Variables={MODEL_PATH=approved_model.joblib}" \
      --region "${REGION}" > /dev/null
else
    echo "Creating new Lambda function..."
    aws lambda create-function \
      --function-name "${FUNCTION_NAME}" \
      --runtime python3.12 \
      --role "${ROLE_ARN}" \
      --handler lambda_function.lambda_handler \
      --code "S3Bucket=${BUCKET},S3Key=lambda/${FUNCTION_NAME}.zip" \
      --memory-size 1024 \
      --timeout 30 \
      --environment "Variables={MODEL_PATH=approved_model.joblib}" \
      --region "${REGION}" > /dev/null
fi

# Wait for function to be active
aws lambda wait function-active-v2 --function-name "${FUNCTION_NAME}" --region "${REGION}" 2>/dev/null || sleep 5

echo "=== 6. Configuring Lambda Function URL ==="
FUNCTION_URL=$(aws lambda get-function-url-config --function-name "${FUNCTION_NAME}" --region "${REGION}" --query 'FunctionUrl' --output text 2>/dev/null || echo "")

if [ -z "${FUNCTION_URL}" ]; then
    echo "Creating Function URL..."
    FUNCTION_URL=$(aws lambda create-function-url-config \
      --function-name "${FUNCTION_NAME}" \
      --auth-type NONE \
      --cors '{
        "AllowOrigins": ["*"],
        "AllowMethods": ["POST", "GET"],
        "AllowHeaders": ["content-type"]
      }' \
      --region "${REGION}" \
      --query 'FunctionUrl' --output text)

    # Add public permission for invoke
    aws lambda add-permission \
      --function-name "${FUNCTION_NAME}" \
      --statement-id FunctionURLAllowPublicAccess \
      --action lambda:InvokeFunctionUrl \
      --principal "*" \
      --function-url-auth-type NONE \
      --region "${REGION}" > /dev/null
fi

echo ""
echo "============================================================"
echo "✅ Lambda Inference Endpoint Successfully Deployed!"
echo "Function Name : ${FUNCTION_NAME}"
echo "Function URL  : ${FUNCTION_URL}"
echo "============================================================"
echo ""
echo "Test command:"
echo "curl -X POST ${FUNCTION_URL} \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -d '{\"instances\": [[298.1, 308.6, 1551.0, 42.8, 0.0, 10.5, 6951.2, 0.0, 0.0, 0.0, 1.0]]}'"
