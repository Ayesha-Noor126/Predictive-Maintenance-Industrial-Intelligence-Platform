#!/usr/bin/env python3
"""Run end-to-end local streaming test pipeline (offline, zero AWS cost).

Simulates the entire real-time streaming architecture:
  1. MultiMachineSimulator generates sensor events (Normal -> Abnormal -> High-Risk)
  2. LocalMockKinesisStream buffers events with partition keys
  3. aws/lambda/stream_consumer decodes, validates, transforms, predicts, and explains
  4. Displays live inference results and SHAP explanations

Usage::

    python scripts/run_local_stream.py
"""

from __future__ import annotations

import base64
import importlib
import logging
import sys
from pathlib import Path

# Ensure src/ and root are importable
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))
sys.path.insert(0, str(_PROJECT_ROOT))

stream_consumer_module = importlib.import_module("aws.lambda.stream_consumer")
stream_consumer_handler = stream_consumer_module.handler
from predictive_maintenance.simulator.kinesis_producer import LocalMockKinesisStream
from predictive_maintenance.simulator.machine_scenarios import OperatingScenario
from predictive_maintenance.simulator.sensor_simulator import MultiMachineSimulator

logging.basicConfig(level=logging.WARNING)


def build_kinesis_event(records: list[dict]) -> dict:
    """Format mock stream records into standard AWS Kinesis Lambda event JSON."""
    return {
        "Records": [
            {
                "kinesis": {
                    "sequenceNumber": r["SequenceNumber"],
                    "partitionKey": r["PartitionKey"],
                    "data": base64.b64encode(r["Data"].encode("utf-8")).decode("utf-8"),
                }
            }
            for r in records
        ]
    }


def main() -> None:
    print("=" * 90)
    print("END-TO-END LOCAL STREAMING PIPELINE SIMULATION")
    print("Producer -> Local Mock Kinesis -> AWS Lambda Stream Consumer -> ML Model + SHAP")
    print("=" * 90 + "\n")

    mock_stream = LocalMockKinesisStream(stream_name="pm-sensor-stream")
    simulator = MultiMachineSimulator(
        machine_ids=["MACHINE_001", "MACHINE_002", "MACHINE_003"],
        interval_seconds=0,  # Run fast for simulation test
    )

    scenarios = [
        (OperatingScenario.NORMAL, 3, "NORMAL OPERATION"),
        (OperatingScenario.ABNORMAL, 3, "ABNORMAL DEGRADATION"),
        (OperatingScenario.HIGH_RISK, 3, "HIGH-RISK CRITICAL CONDITIONS"),
    ]

    for scenario, count, label in scenarios:
        print(f"\n>>> Simulating {label} ({count} readings)...")
        simulator.set_scenario(scenario)

        # 1. Produce readings
        readings = list(simulator.stream_telemetry(max_events=count))
        mock_stream.put_records_batch(readings)

        # 2. Drain stream records and package into Kinesis Lambda event
        buffered_records = mock_stream.consume_all()
        kinesis_event = build_kinesis_event(buffered_records)

        # 3. Invoke Lambda Stream Consumer
        response = stream_consumer_handler(kinesis_event)
        predictions = response.get("predictions", [])

        # 4. Print results
        for p in predictions:
            risk_color = (
                "\033[91m" if p["risk_level"] == "HIGH"
                else "\033[93m" if p["risk_level"] == "MEDIUM"
                else "\033[92m"
            )
            reset_color = "\033[0m"

            modes_str = ", ".join(p["possible_failure_modes"]) or "None"
            top_shap = p["top_contributing_features"][0] if p["top_contributing_features"] else None
            shap_str = f"{top_shap['feature']} ({top_shap['contribution']:+.3f})" if top_shap else "N/A"

            print(
                f"  [{p['machine_id']}] Failure Prob: {p['failure_probability']:.4f} | "
                f"Risk: {risk_color}{p['risk_level']:<6}{reset_color} | "
                f"Modes: {modes_str:<12} | Top SHAP: {shap_str}"
            )

    print("\n" + "=" * 90)
    print("Local streaming pipeline simulation completed successfully.")
    print("=" * 90)


if __name__ == "__main__":
    main()
