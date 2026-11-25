#!/usr/bin/env bash
# =============================================================================
# setup_dynamodb.sh
# Creates DynamoDB table pm-predictions with GSI and TTL for PM Platform
# Region: us-east-1
# Billing: PAY_PER_REQUEST (On-Demand — $0 idle cost)
# =============================================================================
set -euo pipefail

REGION="us-east-1"
ACCOUNT_ID="299324001845"
TABLE_NAME="pm-predictions"
ROLE_NAME="pm-lambda-predict-role"

echo "============================================================"
echo "  Setting up DynamoDB Table: $TABLE_NAME"
echo "  Region: $REGION | Account: $ACCOUNT_ID"
echo "============================================================"

# --- 1. Create DynamoDB Table if it doesn't exist ---
echo ""
echo "[1/4] Checking / Creating DynamoDB Table: $TABLE_NAME..."

if aws dynamodb describe-table --table-name "$TABLE_NAME" --region "$REGION" >/dev/null 2>&1; then
  echo "  Table $TABLE_NAME already exists."
else
  aws dynamodb create-table \
    --table-name "$TABLE_NAME" \
    --attribute-definitions \
      AttributeName=machine_id,AttributeType=S \
      AttributeName=timestamp,AttributeType=S \
      AttributeName=risk_level,AttributeType=S \
    --key-schema \
      AttributeName=machine_id,KeyType=HASH \
      AttributeName=timestamp,KeyType=RANGE \
    --global-secondary-indexes \
      "[
        {
          \"IndexName\": \"RiskLevelIndex\",
          \"KeySchema\": [
            {\"AttributeName\": \"risk_level\", \"KeyType\": \"HASH\"},
            {\"AttributeName\": \"timestamp\", \"KeyType\": \"RANGE\"}
          ],
          \"Projection\": {
            \"ProjectionType\": \"ALL\"
          }
        }
      ]" \
    --billing-mode PAY_PER_REQUEST \
    --region "$REGION" >/dev/null

  echo "  Waiting for table to become ACTIVE..."
  aws dynamodb wait table-exists --table-name "$TABLE_NAME" --region "$REGION"
  echo "  Table $TABLE_NAME is now ACTIVE."
fi

# --- 2. Enable Time-To-Live (TTL) on 'expires_at' ---
echo ""
echo "[2/4] Configuring TTL on 'expires_at' attribute..."
aws dynamodb update-time-to-live \
  --table-name "$TABLE_NAME" \
  --time-to-live-specification "Enabled=true,AttributeName=expires_at" \
  --region "$REGION" >/dev/null || true
echo "  TTL configured on attribute: expires_at"

# --- 3. Grant DynamoDB Write Permissions to pm-lambda-predict-role ---
echo ""
echo "[3/4] Granting DynamoDB permissions to $ROLE_NAME..."

cat << 'EOF' > /tmp/pm-dynamodb-policy.json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "AllowDynamoDBPredictionWrites",
      "Effect": "Allow",
      "Action": [
        "dynamodb:PutItem",
        "dynamodb:BatchWriteItem",
        "dynamodb:UpdateItem",
        "dynamodb:GetItem",
        "dynamodb:Query",
        "dynamodb:Scan"
      ],
      "Resource": [
        "arn:aws:dynamodb:us-east-1:299324001845:table/pm-predictions",
        "arn:aws:dynamodb:us-east-1:299324001845:table/pm-predictions/index/*"
      ]
    }
  ]
}
EOF

aws iam put-role-policy \
  --role-name "$ROLE_NAME" \
  --policy-name "pm-dynamodb-access" \
  --policy-document file:///tmp/pm-dynamodb-policy.json \
  --region "$REGION"
echo "  Policy 'pm-dynamodb-access' attached to $ROLE_NAME."

# --- 4. Verify Table Status ---
echo ""
echo "[4/4] Verifying Table Configuration..."
aws dynamodb describe-table \
  --table-name "$TABLE_NAME" \
  --region "$REGION" \
  --query '{Table:Table.TableName,Status:Table.TableStatus,Billing:Table.BillingModeSummary.BillingMode,ItemCount:Table.ItemCount,GSIs:Table.GlobalSecondaryIndexes[*].IndexName}' \
  --output table

echo ""
echo "============================================================"
echo "  ✅ DynamoDB Table $TABLE_NAME configured successfully!"
echo "============================================================"
