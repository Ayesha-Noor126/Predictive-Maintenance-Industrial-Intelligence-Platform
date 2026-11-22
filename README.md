# Predictive Maintenance & Industrial Intelligence Platform

Batch (AI4I 2020 dataset) and real-time (Python simulator) pipelines built on one shared core:
same Pydantic data contract, same validation, same feature engineering, same model, same output schema.

> **Data caveat:** AI4I 2020 is synthetic tabular data with no real machine IDs or chronology. The model
> predicts failure *risk from operating conditions*. It does not predict time-to-failure or RUL. The
> simulator demonstrates the streaming architecture, not real-world sensor accuracy.

## Setup (Windows/macOS/Linux, VS Code terminal)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # or: pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
pytest
```

## Progress checklist

- [x] **Phase 1: Foundation and shared data contract** (schemas, validation, 26 tests passing)
- [ ] Phase 2: Batch ingestion and S3 data lake
- [ ] Phase 3: Processing and shared feature engineering
- [ ] Phase 4: ML training and evaluation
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

## How batch and streaming share one schema

```
AI4I CSV row  --csv_adapter-->  dict  \
                                        >-- validate_record() --> SensorReading --> feature_engineering --> model --> PredictionResult
Kinesis event --JSON decode-->  dict  /
Real IoT device (future) --same JSON--> identical path
```

Only the adapters differ. A future IoT device just needs to publish the same JSON shape.
For AI4I rows, `machine_id` and `timestamp` are generated, and `is_synthetic_metadata=True` marks them.

## Known assumptions to verify in Phase 2

Validation ranges in `sensor_schema.py` are intentionally wider than the published AI4I ranges and were
**not yet checked against your real CSV** (the dataset could not be downloaded in the build environment).
Phase 2 starts by profiling the actual file.

See `docs/implementation_roadmap.md` for the full step-by-step plan.
