# Deployment & Operational Guide
## Predictive Maintenance & Industrial Intelligence Platform

---

## 1. Architecture Overview

The platform is designed with a strict dual-mode architecture:
- **Local Mode (`PM_RUN_MODE=local`)**: Runs entirely offline using local artifacts, filesystem data lake, and in-memory mocks. Zero cloud costs.
- **AWS Mode (`PM_RUN_MODE=aws`)**: Connects to provisioned AWS infrastructure (S3, Glue, Athena, Kinesis, Lambda, DynamoDB, SNS, CloudWatch) in `us-east-1`.

```
                    ┌──────────────────────────┐
                    │ Multi-Machine Simulator  │
                    │ (MACHINE_001..003)       │
                    └────────────┬─────────────┘
                                 │ PutRecord
                                 ▼
                    ┌──────────────────────────┐
                    │ Amazon Kinesis Stream    │
                    │ (pm-sensor-stream)       │
                    └──────┬────────────┬──────┘
                           │            │
            ┌──────────────┘            └─────────────┐
            ▼                                         ▼
┌─────────────────────────┐               ┌─────────────────────────┐
│ Lambda: Stream Consumer │               │ Lambda: Archive Consumer│
│ (pm-stream-consumer)    │               │ (pm-archive-consumer)   │
└─────┬──────────────┬────┘               └───────────┬─────────────┘
      │              │                                │
      ▼              ▼                                ▼
┌───────────┐  ┌───────────┐                    ┌───────────┐
│ DynamoDB  │  │ SNS Alert │                    │ S3 Lake   │
│ Hot Store │  │ (pm-alerts│                    │ (Raw JSON)│
└───────────┘  └───────────┘                    └───────────┘
```

---

## 2. Quickstart: Launching the Industrial SCADA Console

The platform includes an **Aerodyne Industrial SCADA Console** engineered for operations engineers and control rooms.

### Step 1 — Activate Environment
```bash
cd /home/dev/Downloads/predictive-maintenance-platform-phase1/predictive-maintenance-platform
source .venv/bin/activate
```

### Step 2 — Start the Console Dashboard
```bash
python scripts/run_dashboard.py
```
Then open your browser at:
- **Interactive SCADA Dashboard**: `http://localhost:8000/`
- **OpenAPI / Swagger Documentation**: `http://localhost:8000/docs`

---

## 3. End-to-End Workflow Verification

### Test 1: Full Automated Test Suite (157 Tests)
Verify that all schemas, data transformations, ML inference, and alert services pass:
```bash
pytest tests/ -v
```
Expected output: `157 passed in ~3s`.

### Test 2: Live Kinesis Streaming & Real-Time Scoring
Generate live streaming telemetry from the simulator:
```bash
# Normal operational telemetry (3 machines, 6 events)
python scripts/run_simulator.py --kinesis --stream-name pm-sensor-stream --events 6 --scenario normal

# Critical incident injection (Triggers TWF/OSF failure modes & SNS alerts)
python scripts/run_simulator.py --kinesis --stream-name pm-sensor-stream --events 3 --scenario high_risk
```

### Test 3: Query DynamoDB Prediction History
Inspect scored events directly in the DynamoDB hot store:
```bash
# Query history for a specific machine
aws dynamodb query \
  --table-name pm-predictions \
  --key-condition-expression "machine_id = :m" \
  --expression-attribute-values '{":m": {"S": "MACHINE_001"}}' \
  --region us-east-1 \
  --output table

# Query high-risk incidents via Global Secondary Index (GSI)
aws dynamodb query \
  --table-name pm-predictions \
  --index-name RiskLevelIndex \
  --key-condition-expression "risk_level = :r" \
  --expression-attribute-values '{":r": {"S": "HIGH"}}' \
  --region us-east-1 \
  --output table
```

### Test 4: Inspect Stream Archival in S3
Verify that raw events are partitioned into the data lake without blocking ML scoring:
```bash
aws s3 ls s3://pm-data-lake-dev-20260/raw/events/ --recursive --region us-east-1
```

### Test 5: CloudWatch Operations Dashboard
Access the central operations dashboard in AWS:
`https://us-east-1.console.aws.amazon.com/cloudwatch/home?region=us-east-1#dashboards/dashboard/pm-platform-dashboard`

---

## 4. Cost Management & Resource Teardown

To keep monthly cloud charges negligible during periods of inactivity:

1. **Kinesis Data Streams**: 1 shard costs ~$0.015/hour (~$11/month). Delete or recreate when needed:
   ```bash
   aws kinesis delete-stream --stream-name pm-sensor-stream --region us-east-1
   ```
2. **Lambda & Function URLs**: Zero idle cost. Free Tier includes 1,000,000 requests/month.
3. **DynamoDB**: Configured with `PAY_PER_REQUEST` (On-Demand) — zero idle cost.
4. **S3 Data Lake**: Standard storage charges only per GB stored (~$0.023/GB/month).
