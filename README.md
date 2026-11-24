# Predictive Maintenance & Industrial Intelligence Platform

Batch (AI4I 2020 dataset) and real-time (Python simulator) pipelines built on one shared core:
same Pydantic data contract, same validation, same feature engineering, same model, same output schema.

> **Data caveat:** AI4I 2020 is synthetic tabular data with no real machine IDs or chronology. The model
> predicts failure *risk from operating conditions*. It does not predict time-to-failure or RUL. The
> simulator demonstrates the streaming architecture, not real-world sensor accuracy.

## Setup (Windows/macOS/Linux, VS Code terminal)

```bash
python -m venv .venv
source .venv/bin/activate    
. .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # or: pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
pytest
```

## Progress checklist

- [x] **Phase 1: Foundation and shared data contract** (schemas, validation, 26 tests passing)
- [x] **Phase 2: Batch ingestion and S3 data lake** (CSV adapter, profiling, ingestion pipeline, local data lake, S3 upload — 53 tests passing)
- [x] **Phase 3: Processing and shared feature engineering** (cleaning, domain features, Parquet, S3 features, streaming parity — 67 tests passing)
- [x] **Phase 4: ML training and evaluation** (LogReg, RandomForest, XGBoost, PR-AUC, threshold tuning, SHAP explanations — 75 tests passing)
- [x] **Phase 5: Unified prediction service** (FastAPI REST API, real-time prediction, batch inference, SHAP integration, failure diagnostics — 87 tests passing)
- [x] **Phase 6: Real-time streaming** (multi-machine simulator, Kinesis producer, Lambda stream consumer, S3 archival consumer, local streaming test — 96 tests passing)
- [ ] Phase 7: Maintenance intelligence
- [ ] Phase 5: Unified prediction service
- [ ] Phase 6: Real-time streaming
- [ ] Phase 7: Maintenance intelligence
- [ ] Phase 8: Dashboard and notifications
- [ ] Phase 9: Deployment, monitoring and docs

Nothing has been deployed to AWS. No AWS account is needed for Phase 1.

## Phase 1 contents

| File | Purpose |
|---|---|
| `schemas/sensor_schema.py` | `SensorReading`: the single input contract (units in field names, UTC timestamps, range and consistency checks, `extra="forbid"` as a target-leakage guard) |
| `schemas/prediction_schema.py` | `PredictionResult`: the single output contract for batch and streaming |
| `schemas/validation.py` | `validate_record`, `validate_batch`, `validate_json`: return valid and invalid records, never drop silently |

## Phase 2 contents

| File | Purpose |
|---|---|
| `ingestion/csv_adapter.py` | `load_ai4i_csv`: reads AI4I CSV, maps columns → `SensorReading` fields, generates synthetic timestamps/IDs, separates target labels |
| `ingestion/batch_ingestion.py` | `run_batch_ingestion`: orchestrates read → adapt → validate → store to local data lake |
| `storage/local_storage.py` | `LocalDataLakeStorage`: writes validated JSONL, rejected JSONL, and labels CSV to local directory tree mirroring the S3 layout |
| `scripts/profile_dataset.py` | Profiles AI4I CSV, verifies schema range compatibility, saves report to `docs/dataset_profile.md` |
| `docs/dataset_profile.md` | Generated profile report: all 10,000 rows fit Phase 1 schema ranges, zero nulls, zero constraint violations |

## Phase 3 contents

| File | Purpose |
|---|---|
| `processing/data_cleaning.py` | `assess_data_quality`, `clean_sensor_data`: audits missing values, duplicates, temperature consistency, standardizes types |
| `processing/feature_engineering.py` | `compute_features`, `transform_features`: shared transformations for batch & streaming; base operating conditions, derived domain features (`temp_difference_k`, `mechanical_power_w`, `overstrain_factor`), one-hot `machine_type` |
| `storage/local_storage.py` | Added `write_features`: saves engineered features as Apache Parquet (`data/processed/features/features.parquet`) |
| `storage/s3_storage.py` | Added `upload_features`: syncs Parquet feature store to `s3://<bucket>/processed/features/features.parquet` |
| `scripts/run_feature_pipeline.py` | End-to-end execution of cleaning + feature engineering + Parquet storage + optional S3 upload |
| `aws/glue/batch_etl.py` | AWS Glue batch job script replicating the identical ETL pipeline in the cloud |

## Phase 4 contents

| File | Purpose |
|---|---|
| `ml/train.py` | Stratified 70/15/15 splitting; baseline Logistic Regression with StandardScaler pipeline; Random Forest; XGBoost with `scale_pos_weight` |
| `ml/evaluate.py` | Comprehensive metrics: PR-AUC, ROC-AUC, F1, Precision, Recall, confusion matrix; decision threshold optimizer |
| `ml/explain.py` | SHAP explainer wrapper: computes top contributing features directly into Phase 1 `FeatureContribution` schema |
| `ml/model_loader.py` | `ModelArtifact` & `ModelMetadata` serializer/deserializer via Joblib and JSON |
| `ml/predict.py` | Inference & risk classification engine (`RiskLevel.LOW`, `MEDIUM`, `HIGH`) with integrated SHAP explanations |
| `scripts/run_training.py` | Training runner: compares models on PR-AUC, selects best model (Random Forest), tunes threshold, evaluates on test set, exports artifact |

## Phase 5 contents

| File | Purpose |
|---|---|
| `services/prediction_service.py` | `PredictionService`: unified prediction interface for single-reading and batch processing; manages backends (`LocalModelBackend`, `SageMakerBackend`), failure mode diagnostics, and risk classification |
| `api/app.py` | FastAPI application providing `/predict`, `/predict/batch`, `/health`, and `/model/info` endpoints using Phase 1 schemas |
| `scripts/run_prediction_service.py` | CLI server runner to launch FastAPI via Uvicorn |
| `scripts/run_batch_inference.py` | CLI batch inference runner generating standardized predictions on historical records (`data/processed/predictions/batch_predictions.jsonl`) |

## Phase 6 contents

| File | Purpose |
|---|---|
| `simulator/machine_scenarios.py` | Physics-grounded sensor state generator for `NORMAL`, `ABNORMAL`, and `HIGH_RISK` scenarios conforming to `SensorReading` |
| `simulator/sensor_simulator.py` | `VirtualMachine` (accumulates wear) and `MultiMachineSimulator` (fleet telemetry streaming) |
| `simulator/kinesis_producer.py` | `KinesisProducer` (Boto3 Kinesis publisher) and `LocalMockKinesisStream` (in-memory stream for local offline testing) |
| `aws/lambda/stream_consumer.py` | AWS Lambda stream consumer decoding base64, validating schema, transforming features, and scoring with model + SHAP |
| `aws/lambda/archive_consumer.py` | AWS Lambda archival consumer persisting raw streaming events independently to S3 data lake |
| `scripts/run_simulator.py` | CLI tool to stream telemetry from virtual machines to console or Amazon Kinesis |
| `scripts/run_local_stream.py` | End-to-end local streaming pipeline simulation (Simulator -> Mock Kinesis -> Lambda -> Prediction + SHAP) |

## How batch and streaming share one schema

```
AI4I CSV row  --csv_adapter-->  dict  \
                                        >-- validate_record() --> SensorReading --> feature_engineering --> model --> PredictionResult
Kinesis event --JSON decode-->  dict  /
Real IoT device (future) --same JSON--> identical path
```

Only the adapters differ. A future IoT device just needs to publish the same JSON shape.
For AI4I rows, `machine_id` and `timestamp` are generated, and `is_synthetic_metadata=True` marks them.

## Verified in Phase 2

Validation ranges in `sensor_schema.py` are intentionally wider than the published AI4I ranges and were
**verified against the real CSV** in Phase 2 profiling (see `docs/dataset_profile.md`).
All 10,000 rows fit within the schema ranges. No adjustments were needed.

See `docs/implementation_roadmap.md` for the full step-by-step plan.
