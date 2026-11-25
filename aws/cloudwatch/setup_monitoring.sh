#!/usr/bin/env bash
# =============================================================================
# setup_monitoring.sh
# CloudWatch Monitoring, Alarms, Metric Filters & Dashboard for PM Platform
# Region: us-east-1
# =============================================================================
set -euo pipefail

REGION="us-east-1"
ACCOUNT_ID="299324001845"
STREAM_NAME="pm-sensor-stream"
CONSUMER_FN="pm-stream-consumer"
ARCHIVE_FN="pm-archive-consumer"
INFERENCE_FN="pm-maintenance-inference"

echo "============================================================"
echo "  Setting up CloudWatch Monitoring & Alarms"
echo "  Region: $REGION | Account: $ACCOUNT_ID"
echo "============================================================"

# --- 1. SNS Topic for Alerts ---
echo ""
echo "[1/4] Setting up SNS Alert Topic..."
TOPIC_ARN=$(aws sns create-topic \
  --name "pm-alerts" \
  --region "$REGION" \
  --query 'TopicArn' \
  --output text)
echo "  SNS Topic: $TOPIC_ARN"

# --- 2. Metric Filters on pm-stream-consumer Log Group ---
echo ""
echo "[2/4] Configuring CloudWatch Log Metric Filters..."

# Filter 1: High-Risk Predictions (triggers whenever risk=HIGH is logged)
aws logs put-metric-filter \
  --log-group-name "/aws/lambda/${CONSUMER_FN}" \
  --filter-name "HighRiskPredictionsFilter" \
  --filter-pattern '"risk=HIGH"' \
  --metric-transformations \
    metricName=HighRiskPredictions,metricNamespace=PredictiveMaintenance,metricValue=1,defaultValue=0 \
  --region "$REGION"
echo "  Created Metric Filter: HighRiskPredictions"

# Filter 2: Dead-letter / Invalid Records
aws logs put-metric-filter \
  --log-group-name "/aws/lambda/${CONSUMER_FN}" \
  --filter-name "InvalidRecordsFilter" \
  --filter-pattern '"Dead-lettered record"' \
  --metric-transformations \
    metricName=InvalidRecords,metricNamespace=PredictiveMaintenance,metricValue=1,defaultValue=0 \
  --region "$REGION"
echo "  Created Metric Filter: InvalidRecords"

# --- 3. CloudWatch Alarms ---
echo ""
echo "[3/4] Creating CloudWatch Alarms..."

# Alarm 1: High Risk Machine Alert (Immediate action when high risk occurs)
aws cloudwatch put-metric-alarm \
  --alarm-name "pm-high-risk-machine-alert" \
  --alarm-description "Triggers when a machine sensor reading produces a HIGH risk failure prediction." \
  --namespace "PredictiveMaintenance" \
  --metric-name "HighRiskPredictions" \
  --statistic "Sum" \
  --period 60 \
  --evaluation-periods 1 \
  --threshold 1 \
  --comparison-operator "GreaterThanOrEqualToThreshold" \
  --treat-missing-data "notBreaching" \
  --alarm-actions "$TOPIC_ARN" \
  --region "$REGION"
echo "  Created Alarm: pm-high-risk-machine-alert"

# Alarm 2: Stream Consumer Lambda Errors
aws cloudwatch put-metric-alarm \
  --alarm-name "pm-stream-consumer-errors" \
  --alarm-description "Alerts if pm-stream-consumer encounters execution errors." \
  --namespace "AWS/Lambda" \
  --metric-name "Errors" \
  --dimensions Name=FunctionName,Value="$CONSUMER_FN" \
  --statistic "Sum" \
  --period 300 \
  --evaluation-periods 1 \
  --threshold 1 \
  --comparison-operator "GreaterThanOrEqualToThreshold" \
  --treat-missing-data "notBreaching" \
  --alarm-actions "$TOPIC_ARN" \
  --region "$REGION"
echo "  Created Alarm: pm-stream-consumer-errors"

# Alarm 3: Inference Lambda Errors
aws cloudwatch put-metric-alarm \
  --alarm-name "pm-inference-errors" \
  --alarm-description "Alerts if pm-maintenance-inference Lambda fails during inference calls." \
  --namespace "AWS/Lambda" \
  --metric-name "Errors" \
  --dimensions Name=FunctionName,Value="$INFERENCE_FN" \
  --statistic "Sum" \
  --period 300 \
  --evaluation-periods 1 \
  --threshold 1 \
  --comparison-operator "GreaterThanOrEqualToThreshold" \
  --treat-missing-data "notBreaching" \
  --alarm-actions "$TOPIC_ARN" \
  --region "$REGION"
echo "  Created Alarm: pm-inference-errors"

# Alarm 4: Kinesis Iterator Age (Consumer Lag)
aws cloudwatch put-metric-alarm \
  --alarm-name "pm-kinesis-consumer-lag" \
  --alarm-description "Alerts if stream consumer falls behind Kinesis streaming records (>60 seconds)." \
  --namespace "AWS/Lambda" \
  --metric-name "IteratorAge" \
  --dimensions Name=FunctionName,Value="$CONSUMER_FN" Name=Resource,Value="$CONSUMER_FN" \
  --statistic "Maximum" \
  --period 60 \
  --evaluation-periods 1 \
  --threshold 60000 \
  --comparison-operator "GreaterThanThreshold" \
  --treat-missing-data "notBreaching" \
  --alarm-actions "$TOPIC_ARN" \
  --region "$REGION"
echo "  Created Alarm: pm-kinesis-consumer-lag"

# --- 4. CloudWatch Dashboard ---
echo ""
echo "[4/4] Creating Central CloudWatch Dashboard..."

DASHBOARD_BODY=$(cat <<EOF
{
  "widgets": [
    {
      "type": "metric",
      "x": 0,
      "y": 0,
      "width": 12,
      "height": 6,
      "properties": {
        "view": "timeSeries",
        "stacked": false,
        "metrics": [
          [ "AWS/Lambda", "Invocations", "FunctionName", "${CONSUMER_FN}", { "label": "Stream Consumer Invocations" } ],
          [ "AWS/Lambda", "Invocations", "FunctionName", "${ARCHIVE_FN}", { "label": "Archive Consumer Invocations" } ],
          [ "AWS/Lambda", "Invocations", "FunctionName", "${INFERENCE_FN}", { "label": "Model Inference Invocations" } ]
        ],
        "region": "${REGION}",
        "title": "Platform Lambda Invocations",
        "period": 60
      }
    },
    {
      "type": "metric",
      "x": 12,
      "y": 0,
      "width": 12,
      "height": 6,
      "properties": {
        "view": "timeSeries",
        "stacked": false,
        "metrics": [
          [ "PredictiveMaintenance", "HighRiskPredictions", { "color": "#d62728", "label": "High-Risk Equipment Detections" } ],
          [ "PredictiveMaintenance", "InvalidRecords", { "color": "#ff7f0e", "label": "Invalid Schema Records" } ]
        ],
        "region": "${REGION}",
        "title": "Predictive Maintenance Operational Alerts",
        "period": 60
      }
    },
    {
      "type": "metric",
      "x": 0,
      "y": 6,
      "width": 12,
      "height": 6,
      "properties": {
        "view": "timeSeries",
        "stacked": false,
        "metrics": [
          [ "AWS/Lambda", "Duration", "FunctionName", "${INFERENCE_FN}", { "stat": "Average", "label": "Inference Latency (Avg ms)" } ],
          [ "AWS/Lambda", "Duration", "FunctionName", "${CONSUMER_FN}", { "stat": "Average", "label": "Stream Processing Latency (Avg ms)" } ]
        ],
        "region": "${REGION}",
        "title": "Lambda Latency / Execution Duration",
        "period": 60
      }
    },
    {
      "type": "metric",
      "x": 12,
      "y": 6,
      "width": 12,
      "height": 6,
      "properties": {
        "view": "timeSeries",
        "stacked": false,
        "metrics": [
          [ "AWS/Lambda", "Errors", "FunctionName", "${CONSUMER_FN}", { "color": "#d62728", "label": "Stream Consumer Errors" } ],
          [ "AWS/Lambda", "Errors", "FunctionName", "${INFERENCE_FN}", { "color": "#9467bd", "label": "Inference Errors" } ],
          [ "AWS/Lambda", "IteratorAge", "FunctionName", "${CONSUMER_FN}", "Resource", "${CONSUMER_FN}", { "stat": "Maximum", "label": "Kinesis Iterator Age (ms)" } ]
        ],
        "region": "${REGION}",
        "title": "Error Rates & Stream Consumer Lag",
        "period": 60
      }
    }
  ]
}
EOF
)

aws cloudwatch put-dashboard \
  --dashboard-name "pm-platform-dashboard" \
  --dashboard-body "$DASHBOARD_BODY" \
  --region "$REGION"

echo "  Created Dashboard: pm-platform-dashboard"

echo ""
echo "============================================================"
echo "  ✅ CloudWatch Monitoring & Alarms Configured Successfully!"
echo "  Dashboard URL: https://${REGION}.console.aws.amazon.com/cloudwatch/home?region=${REGION}#dashboards/dashboard/pm-platform-dashboard"
echo "============================================================"
