#!/usr/bin/env bash
# =============================================================================
# setup_bedrock_kb.sh  —  Create the Bedrock Knowledge Base for Phase 7
#
# Prerequisites (must exist before running):
#   - IAM role pm-bedrock-kb-role with the policies defined below
#   - S3 bucket pm-data-lake-dev-2026 with manuals/ prefix containing PDFs
#   - Bedrock model access granted for Claude 3 Haiku in ap-southeast-2
#
# COST WARNING: This creates an OpenSearch Serverless collection (~$0.24/OCU/hr
# minimum 2 OCUs = ~$350/month minimum). DELETE after the demo session.
# Alternative: use the LocalStubKBClient (PM_RUN_MODE=local) at zero cost.
#
# Run:
#   chmod +x aws/bedrock/setup_bedrock_kb.sh
#   ./aws/bedrock/setup_bedrock_kb.sh
# =============================================================================

set -euo pipefail

REGION="ap-southeast-2"
BUCKET="pm-data-lake-dev-2026"
KB_NAME="pm-maintenance-kb"
DATA_PREFIX="manuals/"

ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text --region "${REGION}")
echo "Account: ${ACCOUNT_ID}, Region: ${REGION}"

# ---------------------------------------------------------------------------
# Step 1: IAM role for Bedrock KB (if it doesn't exist)
# ---------------------------------------------------------------------------
ROLE_NAME="pm-bedrock-kb-role"
echo ""
echo "--- Step 1: IAM Role ---"
if aws iam get-role --role-name "${ROLE_NAME}" 2>/dev/null; then
    echo "Role ${ROLE_NAME} already exists."
else
    cat > /tmp/bedrock-trust.json << EOF
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Principal": {"Service": "bedrock.amazonaws.com"},
    "Action": "sts:AssumeRole",
    "Condition": {
      "StringEquals": {"aws:SourceAccount": "${ACCOUNT_ID}"}
    }
  }]
}
EOF
    aws iam create-role \
        --role-name "${ROLE_NAME}" \
        --assume-role-policy-document file:///tmp/bedrock-trust.json

    # S3 read access for manuals
    cat > /tmp/bedrock-s3-policy.json << EOF
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:ListBucket"],
      "Resource": [
        "arn:aws:s3:::${BUCKET}",
        "arn:aws:s3:::${BUCKET}/${DATA_PREFIX}*"
      ]
    }
  ]
}
EOF
    aws iam put-role-policy \
        --role-name "${ROLE_NAME}" \
        --policy-name BedrockKBS3Access \
        --policy-document file:///tmp/bedrock-s3-policy.json

    aws iam attach-role-policy \
        --role-name "${ROLE_NAME}" \
        --policy-arn arn:aws:iam::aws:policy/AmazonBedrockFullAccess

    echo "Created role ${ROLE_NAME}"
fi

ROLE_ARN="arn:aws:iam::${ACCOUNT_ID}:role/${ROLE_NAME}"

# ---------------------------------------------------------------------------
# Step 2: Upload sample equipment manuals to S3 (placeholder PDFs)
# ---------------------------------------------------------------------------
echo ""
echo "--- Step 2: Upload manuals to S3 ---"
echo "Checking for manuals in s3://${BUCKET}/${DATA_PREFIX}"
MANUAL_COUNT=$(aws s3 ls "s3://${BUCKET}/${DATA_PREFIX}" 2>/dev/null | wc -l || echo 0)
if [ "${MANUAL_COUNT}" -eq 0 ]; then
    echo "No manuals found. Creating placeholder SOPs..."

    # Tool Wear SOP
    cat > /tmp/tool_wear_sop.txt << 'EOF'
TOOL MANAGEMENT STANDARD OPERATING PROCEDURE — TM-SOP-001
Section 4.2 — Tool Wear Management

Tool wear limit: 200 minutes of cumulative operation.
When tool_wear_min approaches 180 minutes, pre-stage replacement tool.
At 200 minutes: mandatory tool replacement before next workpiece.
After replacement: 5-minute break-in at 70% feed rate.
Log event in CMMS as Work Order type: Planned Replacement.
Inspect spindle and tool holder for secondary wear damage.
EOF
    aws s3 cp /tmp/tool_wear_sop.txt "s3://${BUCKET}/${DATA_PREFIX}tool_wear_sop.txt"

    # Thermal Management Manual
    cat > /tmp/thermal_management.txt << 'EOF'
THERMAL MANAGEMENT MANUAL — Section 7: Cooling System
Acceptable temperature differential (process - air): minimum 8.6 K.
Coolant concentration target: 6-8% emulsion.
Coolant flow rate minimum: 15 L/min.
If differential < 8.6 K: check coolant nozzle direction, replace degraded coolant.
Inspect chip conveyor for blockage. Check cooling fans and heat sinks.
Do not restart until differential returns above 8.6 K at operating speed.
EOF
    aws s3 cp /tmp/thermal_management.txt "s3://${BUCKET}/${DATA_PREFIX}thermal_management.txt"

    # Power Anomalies Guide
    cat > /tmp/power_anomalies.txt << 'EOF'
DRIVE AND MOTOR MAINTENANCE MANUAL — Section 3: Power Anomalies
Normal operating band: 3,500 W to 9,000 W (mechanical power).
Under 3,500 W: possible idle running, check workpiece engagement.
Over 9,000 W: overload condition, reduce feed rate immediately.
Inspect: drive fault log, motor windings, connectors, power supply voltage.
Verify phase balance; imbalance > 2% indicates supply issue.
EOF
    aws s3 cp /tmp/power_anomalies.txt "s3://${BUCKET}/${DATA_PREFIX}power_anomalies.txt"

    # Overstrain Prevention Standard
    cat > /tmp/overstrain_prevention.txt << 'EOF'
PROCESS ENGINEERING STANDARD — PS-012: Overstrain Prevention
Overstrain factor threshold: tool_wear_min × torque_nm > 11,000 Nm·min.
When exceeded: reduce depth-of-cut by 20% or replace cutting tool.
If recurrence after tool change: escalate to process engineer.
Inspect spindle bearings for play. Check workpiece fixturing.
Review NC program cutting parameters against material data sheet.
EOF
    aws s3 cp /tmp/overstrain_prevention.txt "s3://${BUCKET}/${DATA_PREFIX}overstrain_prevention.txt"

    echo "Manuals uploaded to s3://${BUCKET}/${DATA_PREFIX}"
else
    echo "Found ${MANUAL_COUNT} items in manuals/ prefix. Skipping upload."
fi

# ---------------------------------------------------------------------------
# Step 3: Create Bedrock Knowledge Base
# ---------------------------------------------------------------------------
echo ""
echo "--- Step 3: Create Bedrock Knowledge Base ---"
echo "⚠️  WARNING: This creates an OpenSearch Serverless collection."
echo "    Minimum cost: ~\$350/month (2 OCUs). Delete after demo."
echo ""
read -rp "Continue? (y/N): " CONFIRM
if [[ "${CONFIRM}" != "y" && "${CONFIRM}" != "Y" ]]; then
    echo "Aborted. Set BEDROCK_KB_ID manually or use PM_RUN_MODE=local."
    exit 0
fi

KB_RESPONSE=$(aws bedrock-agent create-knowledge-base \
    --region "${REGION}" \
    --name "${KB_NAME}" \
    --description "Equipment manuals and SOPs for predictive maintenance recommendations" \
    --role-arn "${ROLE_ARN}" \
    --knowledge-base-configuration '{
        "type": "VECTOR",
        "vectorKnowledgeBaseConfiguration": {
            "embeddingModelArn": "arn:aws:bedrock:ap-southeast-2::foundation-model/amazon.titan-embed-text-v2:0"
        }
    }' \
    --storage-configuration '{
        "type": "OPENSEARCH_SERVERLESS",
        "opensearchServerlessConfiguration": {
            "collectionArn": "PLACEHOLDER_REPLACE_WITH_COLLECTION_ARN",
            "vectorIndexName": "pm-maintenance-index",
            "fieldMapping": {
                "vectorField": "embedding",
                "textField": "text",
                "metadataField": "metadata"
            }
        }
    }' 2>&1 || echo "FAILED")

if echo "${KB_RESPONSE}" | grep -q "FAILED"; then
    echo ""
    echo "⚠️  Knowledge Base creation failed (this is expected if OpenSearch collection"
    echo "   does not exist yet). Create the collection first:"
    echo ""
    echo "   1. Go to AWS Console → OpenSearch Serverless → Collections → Create collection"
    echo "   2. Type: Vector search, Name: pm-maintenance-collection"
    echo "   3. Copy the collection ARN and replace PLACEHOLDER_REPLACE_WITH_COLLECTION_ARN above"
    echo "   4. Re-run this script"
    echo ""
    echo "OR use the local stub (zero cost):"
    echo "   export PM_RUN_MODE=local"
    echo "   export BEDROCK_KB_ID=''"
    exit 1
fi

KB_ID=$(echo "${KB_RESPONSE}" | python3 -c "import sys,json; print(json.load(sys.stdin)['knowledgeBase']['knowledgeBaseId'])")
echo "Knowledge Base created: ${KB_ID}"

# ---------------------------------------------------------------------------
# Step 4: Add S3 Data Source
# ---------------------------------------------------------------------------
echo ""
echo "--- Step 4: Add S3 Data Source ---"
aws bedrock-agent create-data-source \
    --region "${REGION}" \
    --knowledge-base-id "${KB_ID}" \
    --name "pm-manuals-s3-source" \
    --data-source-configuration "{
        \"type\": \"S3\",
        \"s3Configuration\": {
            \"bucketArn\": \"arn:aws:s3:::${BUCKET}\",
            \"inclusionPrefixes\": [\"${DATA_PREFIX}\"]
        }
    }"

# ---------------------------------------------------------------------------
# Step 5: Trigger ingestion job
# ---------------------------------------------------------------------------
echo ""
echo "--- Step 5: Start Ingestion Job ---"
aws bedrock-agent start-ingestion-job \
    --region "${REGION}" \
    --knowledge-base-id "${KB_ID}" \
    --data-source-id "$(aws bedrock-agent list-data-sources \
        --knowledge-base-id "${KB_ID}" \
        --query 'dataSourceSummaries[0].dataSourceId' \
        --output text --region "${REGION}")"

echo ""
echo "✅ Bedrock Knowledge Base setup complete!"
echo ""
echo "--- Configure your environment ---"
echo "export PM_RUN_MODE=aws"
echo "export BEDROCK_KB_ID=${KB_ID}"
echo "export BEDROCK_MODEL_ARN=arn:aws:bedrock:ap-southeast-2::foundation-model/anthropic.claude-3-haiku-20240307-v1:0"
echo "export AWS_REGION=${REGION}"
echo ""
echo "--- Verify KB is ACTIVE ---"
echo "aws bedrock-agent get-knowledge-base --knowledge-base-id ${KB_ID} --region ${REGION}"
echo ""
echo "--- IMPORTANT: Delete after demo to avoid ~\$350/month cost ---"
echo "aws bedrock-agent delete-knowledge-base --knowledge-base-id ${KB_ID} --region ${REGION}"
