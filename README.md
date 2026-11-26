# Predictive Maintenance & Industrial Intelligence Platform

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?logo=fastapi&logoColor=white)](src/predictive_maintenance/api/app.py)
[![Pydantic](https://img.shields.io/badge/Pydantic-v2.7+-E92063?logo=pydantic&logoColor=white)](src/predictive_maintenance/schemas/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?logo=scikit-learn&logoColor=white)](src/predictive_maintenance/ml/)
[![AWS](https://img.shields.io/badge/AWS-Serverless%20Architecture-232F3E?logo=amazon-aws&logoColor=white)](docs/deployment_guide.md)
[![Tests](https://img.shields.io/badge/Tests-157%20Passed-22C55E?logo=pytest&logoColor=white)](tests/)

An enterprise-grade, end-to-end industrial predictive maintenance platform integrating **batch processing** (AI4I 2020 predictive maintenance dataset), **real-time streaming** (multi-machine virtual simulator), **calibrated machine learning with SHAP explainability**, **prescriptive standard operating procedures (SOPs)**, **serverless AWS cloud infrastructure**, and a **real-time SCADA control dashboard**.

---

## 1. Executive Summary & Architecture

The platform solves a fundamental problem in industrial IoT: bridging the gap between raw physical sensor streams, calibrated machine learning predictions, and actionable maintenance operations.

### Dual-Mode Architecture
The system follows a strict **dual-mode design principle**:
- **Local Mode (`PM_RUN_MODE=local`)**: Runs entirely offline on local hardware using file-backed storage, local ML model artifacts, and in-memory streaming/DynamoDB mocks. Zero AWS credentials required, zero cloud costs.
- **AWS Cloud Mode (`PM_RUN_MODE=aws`)**: Fully deployed to AWS (Account: `299324001845`, Region: `us-east-1`) utilizing S3, Kinesis Data Streams, AWS Lambda, DynamoDB, SNS, and CloudWatch.

### End-to-End System Topology

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                   DATA SOURCES                                         │
│                                                                                        │
│   Historical AI4I 2020 CSV                         Multi-Machine Virtual Simulator     │
│   (10,000 milling records)                        (MACHINE_001..NNN / Types L, M, H)   │
└──────────────────┬─────────────────────────────────────────────────┬───────────────────┘
                   │                                                 │
                   ▼                                                 ▼
┌──────────────────────────────────────┐          ┌──────────────────────────────────────┐
│       BATCH PIPELINE (S3 / Glue)     │          │    STREAMING INGESTION (Kinesis)     │
│                                      │          │                                      │
│ • Raw Ingestion: S3 bronze lake      │          │ • Amazon Kinesis: pm-sensor-stream   │
│ • Domain Feature Engineering         │          │ • Partitioning: machine_id           │
│ • Clean Parquet: S3 silver lake      │          │ • Lambda Consumer: pm-stream-consumer│
│ • Offline Model Training (XGB/RF)    │          │ • Archival: pm-archive-consumer (S3) │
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
│  • SCADA UI:    Interactive Dashboard (FastAPI REST API, Real-Time Gauges, Scalable)  │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Directory Structure

```text
predictive-maintenance-platform/
├── aws/                                  # AWS infrastructure & serverless definitions
│   ├── cdk/                              # AWS Cloud Development Kit (CDK) IaC application
│   │   ├── app.py                        # Complete multi-tier CDK Stack definition
│   │   └── cdk.json                      # CDK configuration
│   ├── lambda/                           # Serverless Lambda function handlers
│   │   ├── stream_consumer.py            # Kinesis stream processor & real-time inference
│   │   ├── archive_consumer.py           # S3 raw JSON hourly partition archiver
│   │   └── inference_lambda.py           # Standalone inference endpoint Lambda
│   ├── dynamodb/                         # DynamoDB setup scripts & table specs
│   ├── cloudwatch/                       # CloudWatch alarms, metrics & dashboards
│   └── glue/                             # AWS Glue PySpark ETL scripts
├── configs/                              # Configuration files (model thresholds, logging)
├── data/                                 # Local filesystem data lake
│   ├── raw/                              # AI4I raw CSV files
│   ├── processed/                        # Cleaned records
│   └── features/                         # Engineered Parquet feature store
├── docs/                                 # Architecture & operational documentation
│   ├── deployment_guide.md               # Step-by-step production deployment manual
│   ├── dataset_profile.md                # AI4I physical dataset profiling & statistics
│   └── manuals/                          # Industrial SOP operating manuals for failure modes
├── models/                               # Serialized ML artifacts
│   └── approved_model.joblib             # Production Calibrated Random Forest model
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
│   │   └── static/index.html             # Industrial SCADA dashboard frontend
│   ├── schemas/                          # Pydantic v2 data contracts
│   │   ├── sensor_schema.py              # SensorReading, DataSource, MachineType contracts
│   │   ├── prediction_schema.py          # PredictionResult, RiskLevel, FailureMode, Recommendation
│   │   └── validation.py                 # Strict schema validators & error aggregators
│   ├── processing/                       # Feature engineering & preprocessing
│   │   ├── data_cleaning.py              # Outlier detection, Kelvin checks, null handling
│   │   └── feature_engineering.py        # Domain features (ΔT, Power, Overstrain, One-hot)
│   ├── ml/                               # Machine learning training & inference
│   │   ├── train.py                      # Multi-model training (LogReg, RF, XGBoost)
│   │   ├── evaluate.py                   # Precision-Recall AUC & threshold calibration
│   │   ├── explain.py                    # SHAP TreeExplainer integration
│   │   ├── inference.py                  # High-throughput vectorised inference engine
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
│   │   └── recommendation_service.py     # Recommendation enricher
│   └── storage/                          # Data persistence adapters
│       ├── dynamodb_storage.py           # Amazon DynamoDB adapter & Local Mock
│       ├── s3_storage.py                 # Amazon S3 storage adapter & Local Mock
│       └── local_storage.py              # Filesystem storage provider
└── tests/                                # Comprehensive test suite (157 unit/integration tests)
```

---

## 3. The 9 Implementation Phases

The platform was built incrementally across 9 development phases:

| Phase | Title | Key Deliverables | Tests |
|---|---|---|---|
| **Phase 1** | Foundation & Data Contract | `SensorReading`, `PredictionResult`, Pydantic v2 strict schemas, physical sanity checks | 26 |
| **Phase 2** | Batch Ingestion & S3 Lake | AI4I CSV adapter, statistical profiling, local data lake partitioning, S3 storage | 53 |
| **Phase 3** | Feature Engineering | Physics-grounded domain features ($\Delta T$, Power, Overstrain), parity between batch & streaming | 67 |
| **Phase 4** | ML Training & Calibration | Random Forest, Logistic Regression, XGBoost, Precision-Recall AUC tuning, SHAP explainability | 75 |
| **Phase 5** | Unified Prediction Service | FastAPI REST API (`/predict`, `/predict/batch`, `/model/info`, `/health`), Docker readiness | 87 |
| **Phase 6** | Real-Time Streaming | Multi-machine virtual simulator, Kinesis Producer, Lambda stream consumer, S3 archiver | 96 |
| **Phase 7** | CloudWatch & Monitoring | Custom metric namespace `PredictiveMaintenance`, P95 latency alarms, operational dashboard | 108 |
| **Phase 8** | Hot Storage & Notifications | DynamoDB hot store (`pm-predictions`, GSI, TTL), SNS topic (`pm-alerts`), deterministic SOPs | 157 |
| **Phase 9** | Industrial SCADA Console | Real-time frontend, in-process fleet controller, scalable fleet (1-20 units), CDK IaC | **157** |

---

## 4. Machine Learning & Physical Domain Engineering

### A. Physical Domain Features
Milling machine failure cannot be reliably diagnosed from raw sensor readings alone. The platform engineers three critical physics-grounded interaction features:

1. **Thermal Differential ($\Delta T$ in Kelvin)**:
   $$\Delta T = T_{\text{process}} - T_{\text{air}}$$
   Healthy operation maintains $\Delta T \approx 10\text{ K}$. When $\Delta T < 8.6\text{ K}$ and rotational speed is below $1380\text{ RPM}$, heat dissipation failure (**HDF**) occurs.
2. **Mechanical Power (Watts)**:
   $$P_{\text{mech}} = \tau \times \omega = \text{Torque (Nm)} \times \left(\text{Speed (RPM)} \times \frac{2\pi}{60}\right)$$
   Normal milling consumes $1500\text{ W} - 7000\text{ W}$. Power outside $3500\text{ W} - 9000\text{ W}$ triggers power failure (**PWF**).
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

## 5. Live AWS Cloud Infrastructure

All cloud components are provisioned in **`us-east-1`** under AWS Account **`299324001845`**:

| Component | AWS Resource Name | Specification / Configuration |
|---|---|---|
| **Streaming Ingestion** | `pm-sensor-stream` | Amazon Kinesis Data Stream (1 Shard, 24h retention) |
| **Stream Processor** | `pm-stream-consumer` | AWS Lambda (Python 3.12, 256MB, EventSource: Kinesis) |
| **Data Archiver** | `pm-archive-consumer` | AWS Lambda (Python 3.12, batches raw JSON to S3) |
| **Inference Service** | `pm-maintenance-inference` | AWS Lambda with Function URL for direct REST invocation |
| **Hot Storage** | `pm-predictions` | Amazon DynamoDB (PK: `machine_id`, SK: `timestamp`, GSI: `RiskLevelIndex`, TTL: 90 days) |
| **Alerts & Pager** | `pm-alerts` | Amazon SNS Topic (Email & Lambda subscribers) |
| **Monitoring** | `pm-operational-dashboard` | Amazon CloudWatch Dashboard + P95 Latency & Error Alarms |
| **Data Lake** | `pm-data-lake-299324001845` | Amazon S3 bucket (`raw/`, `features/`, `archive/`) |
| **Infrastructure as Code** | [`aws/cdk/app.py`](file:///home/dev/Downloads/predictive-maintenance-platform-phase1/predictive-maintenance-platform/aws/cdk/app.py) | Full AWS CDK multi-tier deployment stack |

---

## 6. Industrial SCADA Dashboard & Control Center

The dashboard served at `http://127.0.0.1:8000/` provides complete operational visibility and control:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ AERODYNE INDUSTRIAL PREDICTIVE INTELLIGENCE CONSOLE                 MODEL v1.0.0 READY │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 7-STAGE PIPELINE: [Simulator] ──► [Kinesis] ──► [Lambda] ──► [ML] ──► [SOP] ──► [Dynamo]│
├──────────────────────────┬──────────────────────────┬──────────────────────────────────┤
│ FLEET MONITORED: 3 Units │ MODEL PR-AUC: 0.943      │ EMITTED EVENTS: 42 (2.0s tick)   │
├──────────────────────────┴──────────────────────────┴──────────────────────────────────┤
│ [🔄 CONTINUOUS SIMULATOR STREAMER]               [🧪 MANUAL TEST INJECTION]            │
│ Target: [⚡ Local] [☁️ AWS Kinesis]                Target: Local REST / Kinesis Stream  │
│ Mode: Normal / Abnormal / High-Risk              Buttons: 🟢 Normal 🟡 Thermal 🔴 TWF │
│ Fleet: Scalable 3, 5, 8, 12 Machines                                                   │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ ACTIVE MACHINE GAUGES: [MACHINE_001 (M)] [MACHINE_002 (L)] [MACHINE_003 (H)] ...      │
│ • Rotational Speed (RPM)  • Torque (Nm)  • Thermal Differential (ΔK)  • Tool Wear (min)│
│ • Live Time-Series Risk Probability Chart with Decision Threshold Marker (0.733)       │
├──────────────────────────────────────────────────────┬─────────────────────────────────┤
│ DIAGNOSIS & SHAP ATTRIBUTION                         │ PRESCRIPTIVE SOP RECOMMENDATIONS│
│ Risk Probability: 98.9% (HIGH RISK)                  │ 1. Halt machine immediately.    │
│ Failure Modes: [TWF] [PWF] [OSF]                     │ 2. Replace cutting tool.        │
│ SHAP Contributions: Tool Wear (+0.312), Torque (+0.1)│ 3. Inspect spindle alignment.   │
├──────────────────────────────────────────────────────┴─────────────────────────────────┤
│ UNIFIED PREDICTION LOG: Filter by [ALL] [☁️ AWS DYNAMODB] [⚡ LOCAL STREAM] [🧪 MANUAL]  │
│ Timestamp | Machine | Provenance | Failure Prob | Risk | Modes | Primary SOP Action   │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### Key Frontend Features:
1. **Clear Routing Visualization**: Instantly toggle between **Local REST scoring** (offline, instant) and **AWS Kinesis cloud ingestion** (Kinesis $\rightarrow$ Lambda $\rightarrow$ DynamoDB $\rightarrow$ SNS).
2. **Dynamic Fleet Scaling**: Scale from 3 up to 12 machines dynamically without restarts. Machine selector tabs are derived from `/simulator/machines`.
3. **Explicit Provenance Tags**: Every prediction is tagged with its true origin:
   - `☁️ AWS DYNAMODB`: Processed through the live cloud stream and retrieved from DynamoDB.
   - `⚡ LOCAL STREAM`: Generated by the background virtual simulator.
   - `🧪 MANUAL TEST`: Injected via test buttons for instant calibration.
4. **Calibrated Physics Scenarios**:
   - 🟢 **Normal**: $1520\text{ RPM}$, $40\text{ Nm}$, wear $15\text{ min}$, $\Delta T = 10\text{ K}$ $\rightarrow$ **LOW risk** ($0.11\%$), 0 failure modes.
   - 🟡 **Abnormal Thermal Stress**: $1340\text{ RPM}$, $54\text{ Nm}$, wear $85\text{ min}$, $\Delta T = 8.2\text{ K}$ $\rightarrow$ **MEDIUM risk** ($46.5\%$), **HDF** failure mode.
   - 🔴 **Critical Tool Failure**: $1350\text{ RPM}$, $68\text{ Nm}$, wear $208\text{ min}$ $\rightarrow$ **HIGH risk** ($98.9\%$), **TWF**, **PWF**, **OSF** failure modes.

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
# Output: 157 passed in ~3.5s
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
| `GET` | `/pipeline/status` | Verified real-time operational status for all 7 pipeline stages |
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
