# Predictive Maintenance & Industrial Intelligence Platform

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?logo=fastapi&logoColor=white)](src/predictive_maintenance/api/app.py)
[![Pydantic](https://img.shields.io/badge/Pydantic-v2.7+-E92063?logo=pydantic&logoColor=white)](src/predictive_maintenance/schemas/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?logo=scikit-learn&logoColor=white)](src/predictive_maintenance/ml/)
[![AWS](https://img.shields.io/badge/AWS-CDK%20%26%20Serverless-232F3E?logo=amazon-aws&logoColor=white)](aws/cdk/app.py)
[![Tests](https://img.shields.io/badge/Tests-157%20Passed-22C55E?logo=pytest&logoColor=white)](tests/)

An enterprise-grade, end-to-end industrial predictive maintenance platform integrating **batch processing** (AI4I 2020 predictive maintenance dataset), **real-time streaming** (scalable multi-machine virtual simulator), **calibrated machine learning with SHAP explainability**, **prescriptive standard operating procedures (SOPs)**, **AWS cloud infrastructure (CDK + Serverless)**, and an **interactive Industrial SCADA Control Console**.

---

## 1. Executive Summary & Architecture

The platform bridges raw physical sensor telemetry, calibrated machine learning inference, explainable diagnostics, and actionable maintenance operations in a single unified architecture.

### Dual-Mode Architecture
The system follows a strict **dual-mode design principle**:
- **Local Mode (`PM_RUN_MODE=local`)**: Runs completely offline on local hardware using file-backed storage, local ML model artifacts, and in-memory streaming/DynamoDB mocks. Zero AWS credentials required, zero cloud costs.
- **AWS Cloud Mode (`PM_RUN_MODE=aws`)**: Deployed to AWS (`us-east-1`) utilizing S3, Kinesis Data Streams, AWS Lambda, DynamoDB, SNS, CloudWatch, and an EC2-hosted FastAPI SCADA console via AWS CDK.

### End-to-End System Topology

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                   DATA SOURCES                                         │
│                                                                                        │
│   Historical AI4I 2020 CSV                         Multi-Machine Virtual Simulator     │
│   (10,000 milling records)                        (MACHINE_001..020 / Types L, M, H)   │
└──────────────────┬─────────────────────────────────────────────────┬───────────────────┘
                   │                                                 │
                   ▼                                                 ▼
┌──────────────────────────────────────┐          ┌──────────────────────────────────────┐
│       BATCH PIPELINE (S3 / Glue)     │          │    STREAMING INGESTION (Kinesis)     │
│                                      │          │                                      │
│ • Raw Ingestion: S3 bronze lake      │          │ • Amazon Kinesis: pm-sensor-stream   │
│ • Domain Feature Engineering         │          │ • Partitioning: machine_id           │
│ • Clean Parquet: S3 silver lake      │          │ • Lambda Consumer: pm-stream-consumer│
│ • Offline Model Training (RF / XGB)  │          │ • Archival: pm-archive-consumer (S3) │
└──────────────────┬───────────────────┘          └──────────────────┬───────────────────┘
                   │                                                 │
                   └───────────────────────┬─────────────────────────┘
                                           │
                                           ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        SHARED PREDICTIVE MAINTENANCE CORE                              │
│                                                                                        │
│  • Single Data Contract:  SensorReading schema (Pydantic v2, extra="forbid")           │
│  • Domain Features:       ΔT (Process-Air), Mechanical Power (W), Overstrain Factor    │
│  • ML Classifier:         Calibrated Random Forest (Threshold: 0.7327, PR-AUC: 0.943)  │
│  • Explainability:        TreeExplainer SHAP (Feature-level contribution attribution)  │
│  • Failure Mode Diagnosis:TWF (Tool Wear), HDF (Thermal), PWF (Power), OSF (Overstrain)│
│  • Prescriptive SOP:      Deterministic maintenance action generator                   │
└──────────────────────────────────────────┬─────────────────────────────────────────────┘
                                           │
                                           ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        STORAGE, ALERTS & PRESENTATION                                  │
│                                                                                        │
│  • Hot Store:   Amazon DynamoDB (pm-predictions, GSI: RiskLevelIndex, TTL: 90 days)    │
│  • Alarms:      Amazon SNS (pm-alerts) + CloudWatch Alarms (Latency, Error Rates)       │
│  • SCADA UI:    Aerodyne Industrial Console (FastAPI REST API, Real-Time Gauges, EC2)  │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Directory Structure

```text
predictive-maintenance-platform/
├── aws/                                  # AWS infrastructure & serverless definitions
│   ├── cdk/                              # AWS Cloud Development Kit (CDK) IaC application
│   │   ├── app.py                        # Production CDK Stack (EC2, EIP, IAM, SG, CloudWatch)
│   │   └── cdk.json                      # CDK configuration
│   ├── lambda/                           # Serverless Lambda function handlers & deploy scripts
│   │   ├── stream_consumer.py            # Kinesis stream processor & real-time inference
│   │   ├── archive_consumer.py           # S3 raw JSON hourly partition archiver
│   │   └── inference_lambda.py           # Standalone inference endpoint Lambda
│   ├── dynamodb/                         # DynamoDB setup scripts & table specs
│   ├── cloudwatch/                       # CloudWatch alarms, metrics & dashboards
│   ├── glue/                             # AWS Glue PySpark ETL scripts
│   ├── sagemaker/                        # SageMaker inference wrapper & packaging scripts
│   └── bedrock/                          # Bedrock Knowledge Base setup script
├── configs/                              # YAML configuration files (model, settings, simulation)
├── data/                                 # Local filesystem data lake
│   ├── raw/                              # AI4I raw CSV files
│   ├── processed/                        # Cleaned records
│   └── features/                         # Engineered Parquet feature store
├── docs/                                 # Architecture & operational documentation
│   ├── dataset_profile.md                # AI4I physical dataset profiling & statistics
│   └── manuals/                          # Industrial SOP operating manuals for failure modes
├── grafana/                              # Grafana dashboard export JSON
├── models/                               # Serialized ML artifacts & metadata
│   ├── approved_model.joblib             # Production Calibrated Random Forest model
│   └── approved_model_metadata.json      # Threshold, hyperparameters & evaluation metrics
├── screen-shot/                          # Dashboard UI screenshots
│   ├── dashboard.png                     # Fleet Overview (KPI cards & machine grid)
│   ├── dashboard02.png                   # Fleet Overview (LOW / MEDIUM / HIGH risk units)
│   ├── machine-telemetry.png             # Machine Telemetry, SHAP & Failure Probability chart
│   ├── simulator-pipeline.png            # Simulator & Pipeline control panel
│   └── prediction-history.png            # Unified Prediction History log with provenance
├── scripts/                              # Executable CLI utility scripts
│   ├── run_dashboard.py                  # Launch SCADA dashboard server (http://127.0.0.1:8000)
│   ├── run_simulator.py                  # Multi-machine sensor simulator (CLI / Kinesis)
│   ├── run_local_stream.py               # End-to-end local streaming test pipeline
│   ├── run_training.py                   # Train, calibrate & evaluate baseline ML models
│   ├── run_batch_pipeline.py             # Execute batch ingestion and processing
│   ├── run_feature_pipeline.py           # Generate feature parquet datasets
│   ├── run_batch_inference.py            # Score offline batch datasets
│   └── profile_dataset.py                # Compute physical distributions and correlations
├── src/predictive_maintenance/           # Production Python package source code
│   ├── api/                              # REST API presentation tier
│   │   ├── app.py                        # FastAPI application & REST route definitions
│   │   └── static/index.html             # Aerodyne Industrial SCADA dashboard frontend
│   ├── schemas/                          # Pydantic v2 data contracts
│   │   ├── sensor_schema.py              # SensorReading, DataSource, MachineType contracts
│   │   ├── prediction_schema.py          # PredictionResult, RiskLevel, FailureMode, Recommendation
│   │   └── validation.py                 # Strict schema validators & error aggregators
│   ├── ingestion/                        # Batch CSV ingestion & lake adapters
│   ├── processing/                       # Feature engineering & preprocessing
│   │   ├── data_cleaning.py              # Outlier detection, Kelvin checks, null handling
│   │   └── feature_engineering.py        # Domain features (ΔT, Power, Overstrain, One-hot)
│   ├── ml/                               # Machine learning training & inference
│   │   ├── train.py                      # Multi-model training (LogReg, RF, XGBoost)
│   │   ├── evaluate.py                   # Precision-Recall AUC & threshold calibration
│   │   ├── explain.py                    # SHAP TreeExplainer integration
│   │   ├── inference.py                  # High-throughput vectorized inference engine
│   │   └── model_loader.py               # ModelArtifact encapsulation
│   ├── services/                         # Core orchestration services
│   │   ├── prediction_service.py         # Unified PredictionService (Local / Lambda URL)
│   │   ├── simulation_manager.py         # Thread-safe virtual fleet controller
│   │   └── alert_service.py              # SNS notification dispatcher with deduplication
│   ├── simulator/                        # Virtual physics telemetry generator
│   │   ├── sensor_simulator.py           # MultiMachineSimulator & VirtualMachine state
│   │   ├── machine_scenarios.py          # Physics generators for Normal, Abnormal, High Risk
│   │   └── kinesis_producer.py           # Boto3 Kinesis Producer & Local Mock Queue
│   ├── recommendations/                  # Prescriptive engineering recommendations
│   │   ├── rule_engine.py                # Deterministic failure-mode SOP mapper
│   │   ├── bedrock_client.py             # Optional Amazon Bedrock SOP retrieval client
│   │   └── recommendation_service.py     # Recommendation enricher
│   └── storage/                          # Data persistence adapters
│       ├── dynamodb_storage.py           # Amazon DynamoDB adapter & Local Mock
│       ├── s3_storage.py                 # Amazon S3 storage adapter & Local Mock
│       └── local_storage.py              # Filesystem storage provider
└── tests/                                # Comprehensive test suite (157 unit/integration tests)
```

---

## 3. Core Platform Capabilities & Architecture Layers

The platform is organized into six modular engineering layers with strict separation of concerns and full offline-to-cloud parity:

| Layer | Module Scope | Key Capabilities |
|---|---|---|
| **Data Contracts & Validation** | `schemas/`, `ingestion/` | Strict Pydantic v2 `SensorReading` and `PredictionResult` contracts (`extra="forbid"`), physical sanity bounds (Kelvin temperatures, positive RPM/torque), and batch AI4I CSV ingestion. |
| **Lakehouse & Feature Engineering** | `processing/`, `storage/s3_storage.py`, `aws/glue/` | Deterministic physics-grounded feature transforms ($\Delta T$, mechanical power, overstrain factor, variant one-hot encoding) with guaranteed batch-to-streaming parity. |
| **Calibrated ML & Explainability** | `ml/`, `models/` | Class-weighted `RandomForestClassifier` calibrated via Precision-Recall AUC (`0.9430`, threshold `0.7327`), vectorized scoring, and per-prediction SHAP `TreeExplainer` feature attributions. |
| **Streaming Telemetry & Serverless Compute** | `simulator/`, `services/simulation_manager.py`, `aws/lambda/` | Scalable multi-machine physics simulator (1–20 units), toggleable routing between local `/predict` and Amazon Kinesis Data Streams (`pm-sensor-stream`), plus Lambda stream and S3 archival consumers. |
| **Prescriptive SOPs, Storage & Alerting** | `recommendations/`, `storage/dynamodb_storage.py`, `services/alert_service.py` | Deterministic 5-mode AI4I maintenance recommendations backed by `docs/manuals/`, Amazon DynamoDB hot storage (`pm-predictions` with 90-day TTL and `RiskLevelIndex` GSI), Amazon SNS incident alerts, and CloudWatch alarms. |
| **SCADA Console & Infrastructure as Code** | `api/`, `aws/cdk/` | FastAPI REST service and responsive Aerodyne SCADA frontend deployed to AWS via `AerodynePlatformDeploymentStack` (EC2, static Elastic IP, least-privilege IAM role, Security Group, and CloudWatch health checks). |

---

## 4. Machine Learning & Physical Domain Engineering

### A. Physical Domain Features
Milling machine failure cannot be reliably diagnosed from raw sensor readings alone. The platform engineers three physics-grounded interaction features:

1. **Thermal Differential ($\Delta T$ in Kelvin)**:
   $$\Delta T = T_{\text{process}} - T_{\text{air}}$$
   Healthy operation maintains $\Delta T \approx 10\text{ K}$. When $\Delta T < 8.6\text{ K}$ and rotational speed is below $1380\text{ RPM}$, heat dissipation failure (**HDF**) occurs.
2. **Mechanical Power (Watts)**:
   $$P_{\text{mech}} = \tau \times \omega = \text{Torque (Nm)} \times \left(\text{Speed (RPM)} \times \frac{2\pi}{60}\right)$$
   Normal milling operates safely within $3500\text{ W} - 9000\text{ W}$. Power outside this envelope triggers power failure (**PWF**).
3. **Overstrain Factor**:
   $$\text{Overstrain} = \text{Tool Wear (min)} \times \text{Torque (Nm)}$$
   Tool breakage (**OSF**) occurs when this product exceeds variant-specific limits: $11,000\text{ min}\cdot\text{Nm}$ (Type L), $12,000$ (Type M), or $13,000$ (Type H).

### B. Machine Learning Model & Calibrated Threshold
- **Selected Model**: `RandomForestClassifier` (100 estimators, max depth 10, balanced class weighting)
- **Class Imbalance Handling**: Machine failures occur in only $3.39\%$ of operating records. Training balances class weights and optimizes for **Precision-Recall AUC (PR-AUC)** rather than misleading ROC-AUC.
- **Calibrated Decision Threshold**: Set to **`0.7327`** to maximize the F1-score and prevent costly false-alarm production halts:
  - **Accuracy**: $99.40\%$
  - **Precision**: $100.0\%$ (Zero false positives on test split)
  - **Recall**: $82.35\%$
  - **F1-Score**: $0.9032$
  - **PR-AUC**: **`0.9430`**
  - **ROC-AUC**: **`0.9834`**

### C. The 5 AI4I Failure Modes
When failure risk exceeds the threshold, the system classifies the acute failure mode:
- **`TWF` (Tool Wear Failure)**: Cumulative wear exceeding $200-240\text{ min}$.
- **`HDF` (Heat Dissipation Failure)**: Insufficient cooling differential ($\Delta T < 8.6\text{ K}$).
- **`PWF` (Power Failure)**: Drive motor overloaded or stalled ($P < 3500\text{ W}$ or $P > 9000\text{ W}$).
- **`OSF` (Overstrain Failure)**: Combined high torque and severe tool wear exceeding mechanical limits.
- **`RNF` (Random Failure)**: Uncorrelated mechanical failure ($0.1\%$ background probability).

---

## 5. AWS Cloud Infrastructure & Deployment

All cloud components are provisioned in **`us-east-1`** and integrated through AWS CDK:

| Component | AWS Resource Name | Specification / Configuration |
|---|---|---|
| **Web Console & API Host** | `AerodynePlatformDeploymentStack` | EC2 (`t3.small`, Ubuntu 24.04), static Elastic IP, Security Group (ports `80`/`8000`), IAM Instance Role (SSM + least-privilege service access) |
| **Streaming Ingestion** | `pm-sensor-stream` | Amazon Kinesis Data Stream (1 Shard, 24h retention) |
| **Stream Processor** | `pm-stream-consumer` | AWS Lambda (Python 3.12, 256MB, EventSource: Kinesis) |
| **Data Archiver** | `pm-archive-consumer` | AWS Lambda (Python 3.12, batches raw JSON to S3) |
| **Inference Service** | `pm-maintenance-inference` | AWS Lambda with Function URL for direct REST invocation |
| **Hot Storage** | `pm-predictions` | Amazon DynamoDB (PK: `machine_id`, SK: `timestamp`, GSI: `RiskLevelIndex`, TTL: 90 days) |
| **Alerts & Pager** | `pm-alerts` | Amazon SNS Topic (Email & Lambda subscribers) |
| **Monitoring** | `pm-operational-dashboard` | Amazon CloudWatch Dashboard + EC2 Status Check & P95 Latency/Error Alarms |
| **Data Lake** | `pm-data-lake-dev-20260` | Amazon S3 bucket (`raw/`, `features/`, `archive/`, `deploy/`) |
| **Infrastructure as Code** | [`aws/cdk/app.py`](aws/cdk/app.py) | AWS CDK stack importing existing data/streaming resources and provisioning public console hosting |

---

## 6. Industrial SCADA Dashboard & Screenshots

The **Aerodyne Industrial Intelligence Console** (served locally at `http://127.0.0.1:8000/` or publicly via Elastic IP on AWS) provides four dedicated operational views:

### 1. Fleet Overview (`Fleet Overview`)
Displays top-level KPI summary cards (**Active Fleet**, **Fleet Health State**, and **DynamoDB Hot Store** record count), risk severity filters (`All Units`, `Healthy`, `Warning`, `Critical`), and a scalable grid of virtual milling machines (`MACHINE_001` through `MACHINE_016+`) color-coded by risk classification.

![Fleet Overview — KPI Header & Machine Grid](screen-shot/dashboard.png)

![Fleet Overview — Multi-Severity Machine Cards](screen-shot/dashboard02.png)

### 2. Machine Telemetry & Diagnostics (`Machine Telemetry`)
Provides deep inspection for any selected unit with **Physical Condition Gauges** (Rotational Speed, Operating Torque, Thermal $\Delta T$, Cumulative Tool Wear), a live **Failure Probability History** trend chart marked with the calibrated `73.27%` decision threshold, **AI4I Physical Failure Modes Diagnosis**, **Top SHAP Feature Contributions**, and **Prescriptive SOP Maintenance Actions**.

![Machine Telemetry & SHAP Diagnostics](screen-shot/machine-telemetry.png)

### 3. Simulator & Pipeline Control (`Simulator & Pipeline`)
Separates continuous background fleet simulation from single-event test injection. Operators can dynamically switch the **Telemetry Destination** between **Local FastAPI (`/predict`)** and **AWS Kinesis Stream (`pm-sensor-stream`)**, configure the operating scenario (`Normal`, `Abnormal`, `High Risk`), scale fleet size, adjust streaming tick rates, and inject calibrated test events (`Normal`, `Thermal`, `Critical`).

![Simulator & Pipeline Control Center](screen-shot/simulator-pipeline.png)

### 4. Unified Prediction History (`Prediction History`)
Presents a filterable time-series audit log combining records queried from **Amazon DynamoDB**, **Local Stream**, and **Manual Tests** with explicit provenance badges, failure probabilities, active failure modes, and primary prescribed engineering actions.

![Unified Prediction History Log](screen-shot/prediction-history.png)

### Calibrated Physics Scenarios
- **Normal**: $1520\text{ RPM}$, $40\text{ Nm}$, wear $15\text{ min}$, $\Delta T = 10\text{ K}$ $\rightarrow$ **LOW risk** ($< 1\%$), 0 failure modes.
- **Abnormal (Thermal Stress)**: $1340\text{ RPM}$, $54\text{ Nm}$, wear $85\text{ min}$, $\Delta T = 8.2\text{ K}$ $\rightarrow$ **MEDIUM risk** ($\approx 46\%$), **HDF** failure mode.
- **Critical (High Risk)**: $1350\text{ RPM}$, $68\text{ Nm}$, wear $208\text{ min}$ $\rightarrow$ **HIGH risk** ($> 95\%$), **TWF**, **PWF**, **OSF** failure modes.

---

## 7. Installation, Setup & Verification

### Prerequisites
- Linux / macOS / Windows WSL2
- Python 3.11 or 3.12
- AWS CLI configured (optional; only needed if running in `PM_RUN_MODE=aws`)

### 1. Environment Setup
```bash
# Clone repository
git clone https://github.com/Ayesha-Noor126/Predictive-Maintenance-Industrial-Intelligence-Platform.git
cd Predictive-Maintenance-Industrial-Intelligence-Platform

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install package in editable mode with development dependencies
pip install -e ".[dev]"

# Configure environment file
cp .env.example .env
```

### 2. Launch the SCADA Control Dashboard
```bash
python scripts/run_dashboard.py
```
Open your browser at **`http://127.0.0.1:8000/`**. Interactive OpenAPI documentation is available at **`http://127.0.0.1:8000/docs`**.

### 3. Run the Test Suite
Execute the comprehensive test suite verifying schemas, data cleaning, features, models, inference, recommendations, simulator, DynamoDB, S3, and alert services:
```bash
pytest tests/ -v
# Output: 157 passed
```

### 4. Running CLI Simulator Scripts
- **Stream 10 events locally to console:**
  ```bash
  python scripts/run_simulator.py --scenario normal --events 10 --interval 0.5
  ```
- **Stream high-risk failure events to Amazon Kinesis:**
  ```bash
  python scripts/run_simulator.py --kinesis --stream-name pm-sensor-stream --scenario high_risk --events 5
  ```
- **Execute end-to-end local streaming test (Producer $\rightarrow$ Mock Kinesis $\rightarrow$ Lambda Consumer $\rightarrow$ Model $\rightarrow$ SHAP):**
  ```bash
  python scripts/run_local_stream.py
  ```

---

## 8. REST API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the interactive Industrial SCADA Dashboard |
| `GET` | `/health` | Health check, model status, version, and calibrated threshold |
| `GET` | `/model/info` | Model metadata, feature names, evaluation metrics, and hyperparameters |
| `GET` | `/pipeline/status` | Verified real-time operational status across pipeline stages |
| `GET` | `/aws/status` | Real-time connectivity checks for Kinesis, DynamoDB, and SNS |
| `GET` | `/history` | Query combined prediction history from DynamoDB and local memory |
| `POST` | `/predict` | Predict failure risk and SHAP contributions for a single `SensorReading` |
| `POST` | `/predict/batch` | Vectorized failure classification across a batch of readings |
| `POST` | `/recommend` | Enrich a `PredictionResult` with prescriptive rule-based SOP actions |
| `GET` | `/simulator/status` | Get current state, counters, and rate of the background simulator |
| `GET` | `/simulator/machines` | List all active machines in the virtual fleet with current tool wear |
| `POST` | `/simulator/start` | Start the background multi-machine streaming thread |
| `POST` | `/simulator/stop` | Stop the background multi-machine streaming thread |
| `POST` | `/simulator/configure` | Reconfigure fleet size (1-20), scenario, interval, or target route |
| `POST` | `/simulator/inject` | Instantly inject a single test reading (Local REST or AWS Kinesis) |

---

## 9. Developer Guidelines & Constraints

When extending or maintaining this codebase:
1. **Single Data Contract**: Never create alternative schemas for sensor readings. All ingress must be validated against `SensorReading` (`src/predictive_maintenance/schemas/sensor_schema.py`) with `extra="forbid"`.
2. **Do Not Retrain Without Justification**: The model artifact at `models/approved_model.joblib` is calibrated with PR-AUC $0.9430$ and threshold $0.7327$. Maintain compatibility with this feature space.
3. **Keep Tests Passing**: All PRs and modifications must pass the 157 pytest tests (`pytest tests/`).
4. **Dual-Mode Parity**: Any new feature interacting with AWS services must include a local fallback or mock so the platform functions completely offline when `PM_RUN_MODE=local`.
5. **No Hardcoded Credentials**: AWS access must strictly rely on standard IAM roles, environment variables, or SSO profiles.

---

## 10. License & Credits

- **Dataset**: AI4I 2020 Predictive Maintenance Dataset (UCI Machine Learning Repository).
- **Author**: Aerodyne Industrial Intelligence & Predictive Maintenance Team.
- **License**: MIT License.
