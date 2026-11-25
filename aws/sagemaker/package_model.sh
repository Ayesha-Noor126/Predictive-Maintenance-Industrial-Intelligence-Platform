#!/usr/bin/env bash
# =============================================================================
# package_model.sh  —  Build the SageMaker model.tar.gz deployment artifact
#
# Run from the project root:
#   chmod +x aws/sagemaker/package_model.sh
#   ./aws/sagemaker/package_model.sh
#
# Output: /tmp/pm-sagemaker-model.tar.gz  (ready to upload to S3)
#
# Contents of the archive:
#   model.joblib     — trained ModelArtifact (Phase 4)
#   inference.py     — SageMaker inference script (this phase)
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MODEL_SRC="${PROJECT_ROOT}/models/approved_model.joblib"
INFERENCE_SRC="${SCRIPT_DIR}/inference.py"
STAGING_DIR="/tmp/pm-sagemaker-staging"
OUTPUT_TAR="/tmp/pm-sagemaker-model.tar.gz"

echo "=== Predictive Maintenance — SageMaker Model Packager ==="
echo "Project root: ${PROJECT_ROOT}"

# Validate inputs
if [ ! -f "${MODEL_SRC}" ]; then
    echo "ERROR: Model not found at ${MODEL_SRC}"
    echo "       Run:  python scripts/run_training.py  to train the model first."
    exit 1
fi

if [ ! -f "${INFERENCE_SRC}" ]; then
    echo "ERROR: inference.py not found at ${INFERENCE_SRC}"
    exit 1
fi

# Stage files
rm -rf "${STAGING_DIR}"
mkdir -p "${STAGING_DIR}"
cp "${MODEL_SRC}"    "${STAGING_DIR}/model.joblib"
cp "${INFERENCE_SRC}" "${STAGING_DIR}/inference.py"

# Build tar.gz (SageMaker requires flat structure at root)
tar -czf "${OUTPUT_TAR}" -C "${STAGING_DIR}" .

echo ""
echo "✅ Model package built: ${OUTPUT_TAR}"
echo ""
echo "--- Next steps ---"
echo "1. Upload to S3:"
echo "   aws s3 cp ${OUTPUT_TAR} s3://pm-data-lake-dev-20260/sagemaker/models/approved_model.tar.gz --region us-east-1"
echo ""
echo "2. Create SageMaker model (replace ACCOUNT_ID):"
echo "   ACCOUNT_ID=\$(aws sts get-caller-identity --query Account --output text)"
echo "   aws sagemaker create-model \\"
echo "     --region us-east-1 \\"
echo "     --model-name pm-maintenance-model \\"
echo "     --primary-container '{"
echo "       \"Image\": \"683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3\","
echo "       \"ModelDataUrl\": \"s3://pm-data-lake-dev-20260/sagemaker/models/approved_model.tar.gz\","
echo "       \"Environment\": {\"SAGEMAKER_PROGRAM\": \"inference.py\"}"
echo "     }' \\"
echo "     --execution-role-arn \"arn:aws:iam::\${ACCOUNT_ID}:role/pm-sagemaker-role\""
echo ""
echo "3. Create endpoint config and deploy (see aws-infrastructure-roadmap.md Step 4)"
