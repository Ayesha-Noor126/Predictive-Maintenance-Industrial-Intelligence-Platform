#!/usr/bin/env python3
"""Run multi-machine sensor simulator and stream telemetry.

Usage::

    # Generate normal telemetry to console (10 events)
    python scripts/run_simulator.py --scenario normal --events 10

    # Generate high-risk conditions
    python scripts/run_simulator.py --scenario high_risk --events 6 --interval 0.5

    # Stream to AWS Kinesis Data Streams
    python scripts/run_simulator.py --kinesis --stream-name pm-sensor-stream
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure src/ is importable
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from predictive_maintenance.simulator.kinesis_producer import KinesisProducer
from predictive_maintenance.simulator.machine_scenarios import OperatingScenario
from predictive_maintenance.simulator.sensor_simulator import MultiMachineSimulator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_simulator")


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Machine Sensor Simulator")
    parser.add_argument(
        "--scenario",
        type=str,
        default="normal",
        choices=["normal", "abnormal", "high_risk"],
        help="Operating scenario",
    )
    parser.add_argument("--machines", type=int, default=3, help="Number of virtual machines")
    parser.add_argument("--interval", type=float, default=1.0, help="Interval in seconds between ticks")
    parser.add_argument("--events", type=int, default=15, help="Total events to emit (None for infinite)")
    parser.add_argument("--kinesis", action="store_true", help="Publish events to Amazon Kinesis")
    parser.add_argument("--stream-name", type=str, default="pm-sensor-stream", help="Kinesis stream name")

    args = parser.parse_args()

    machine_ids = [f"MACHINE_{i+1:03d}" for i in range(args.machines)]
    scenario = OperatingScenario(args.scenario)

    simulator = MultiMachineSimulator(
        machine_ids=machine_ids,
        scenario=scenario,
        interval_seconds=args.interval,
    )

    producer = None
    if args.kinesis:
        logger.info("Initializing Kinesis producer for stream: %s", args.stream_name)
        producer = KinesisProducer(stream_name=args.stream_name)

    print("=" * 80)
    print(f"Starting Sensor Simulator: {len(machine_ids)} machines ({', '.join(machine_ids)})")
    print(f"Scenario: {scenario.value.upper()} | Interval: {args.interval}s | Max Events: {args.events}")
    print("=" * 80)

    for reading in simulator.stream_telemetry(max_events=args.events):
        print(
            f"[{reading.timestamp.strftime('%H:%M:%S')}] {reading.machine_id} ({reading.machine_type.value}) | "
            f"Air={reading.air_temperature_k}K | Proc={reading.process_temperature_k}K | "
            f"RPM={reading.rotational_speed_rpm} | Torque={reading.torque_nm}Nm | Wear={reading.tool_wear_min:.1f}m"
        )

        if producer:
            producer.put_record(reading)

    print("=" * 80)
    print("Simulator run finished.")


if __name__ == "__main__":
    main()
