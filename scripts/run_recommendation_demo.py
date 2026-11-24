#!/usr/bin/env python3
"""Phase 7 end-to-end recommendation demo script.

Runs the full pipeline locally:
  1. Load approved model (Phase 4)
  2. Generate sensor readings for each scenario
  3. Predict failure probability and risk (Phase 5)
  4. Enrich with recommendations (Phase 7 — rule engine + local KB stub)
  5. Print formatted output

No AWS required. Set PM_RUN_MODE=aws + BEDROCK_KB_ID to use real Bedrock.

Usage:
    python scripts/run_recommendation_demo.py
    PM_RUN_MODE=aws BEDROCK_KB_ID=kb-xxx python scripts/run_recommendation_demo.py
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from predictive_maintenance.recommendations.recommendation_service import RecommendationService
from predictive_maintenance.schemas.sensor_schema import DataSource, MachineType, SensorReading
from predictive_maintenance.services.prediction_service import PredictionService

MODEL_PATH = Path(__file__).parent.parent / "models" / "approved_model.joblib"

SCENARIOS = [
    {
        "name": "Normal Operation",
        "reading": dict(
            machine_id="M-NORMAL",
            machine_type=MachineType.MEDIUM,
            air_temperature_k=298.1,
            process_temperature_k=308.6,
            rotational_speed_rpm=1551.0,
            torque_nm=42.8,
            tool_wear_min=0.0,
        ),
    },
    {
        "name": "Tool Wear — HIGH RISK",
        "reading": dict(
            machine_id="M-TWF",
            machine_type=MachineType.HIGH,
            air_temperature_k=298.0,
            process_temperature_k=310.0,
            rotational_speed_rpm=1200.0,
            torque_nm=70.0,
            tool_wear_min=220.0,  # > 200 → TWF
        ),
    },
    {
        "name": "Heat Dissipation — MEDIUM RISK",
        "reading": dict(
            machine_id="M-HDF",
            machine_type=MachineType.LOW,
            air_temperature_k=305.0,
            process_temperature_k=313.0,  # diff = 8.0 K < 8.6 → HDF
            rotational_speed_rpm=1300.0,  # < 1380 → HDF
            torque_nm=50.0,
            tool_wear_min=120.0,
        ),
    },
    {
        "name": "Power Failure — HIGH RISK",
        "reading": dict(
            machine_id="M-PWF",
            machine_type=MachineType.HIGH,
            air_temperature_k=298.0,
            process_temperature_k=310.0,
            rotational_speed_rpm=1800.0,
            torque_nm=5.0,  # low torque → low power → PWF
            tool_wear_min=200.0,
        ),
    },
]


def _separator(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print("=" * 60)


def main() -> None:
    if not MODEL_PATH.exists():
        print(f"ERROR: Model not found at {MODEL_PATH}")
        print("       Run: python scripts/run_training.py")
        sys.exit(1)

    pred_service = PredictionService.from_local_model(MODEL_PATH)
    rec_service = RecommendationService()  # auto-selects local stub or Bedrock from env

    for scenario in SCENARIOS:
        _separator(scenario["name"])

        reading = SensorReading(
            timestamp=datetime.now(timezone.utc),
            source=DataSource.SIMULATED_STREAM,
            is_synthetic_metadata=True,
            **scenario["reading"],
        )

        result = pred_service.predict_reading(reading, explain=True)
        enriched = rec_service.enrich(result)
        rec = enriched.recommendation

        print(f"Machine ID     : {enriched.machine_id}")
        print(f"Risk Level     : {enriched.risk_level.value}")
        print(f"Failure Prob   : {enriched.failure_probability:.4f}")
        print(f"Failure Modes  : {[m.value for m in enriched.possible_failure_modes]}")
        if enriched.top_contributing_features:
            print("Top Features   :")
            for fc in enriched.top_contributing_features[:3]:
                print(f"  {fc.feature:<30} {fc.contribution:+.4f}")

        print("\n📋 Rule-Based Actions:")
        for i, action in enumerate(rec.rule_based_actions, 1):
            print(f"  {i}. {action}")

        if rec.llm_explanation:
            print("\n📖 Knowledge Base Explanation:")
            # Wrap at 70 chars for readability
            for para in rec.llm_explanation.split("\n\n"):
                print(f"  {para}\n")
        else:
            print("\n📖 Knowledge Base: (PM_RUN_MODE=local — set PM_RUN_MODE=aws + BEDROCK_KB_ID for real Bedrock)")

        print(f"\n⚠️  {rec.disclaimer}")


if __name__ == "__main__":
    main()
