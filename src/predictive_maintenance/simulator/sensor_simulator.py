"""Multi-machine sensor simulator producing continuous telemetry.

Creates virtual industrial machines that generate continuous, physically valid
sensor readings and validate them against the Phase 1 ``SensorReading`` contract.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Generator, Iterator

from predictive_maintenance.schemas.sensor_schema import DataSource, MachineType, SensorReading
from predictive_maintenance.schemas.validation import validate_record
from predictive_maintenance.simulator.machine_scenarios import (
    OperatingScenario,
    ScenarioGenerator,
    SimulatedSensorValues,
)

logger = logging.getLogger(__name__)


class VirtualMachine:
    """Represents one physical milling machine with internal state."""

    def __init__(
        self,
        machine_id: str,
        machine_type: MachineType = MachineType.MEDIUM,
        initial_tool_wear: float = 0.0,
        wear_rate_per_reading: float = 0.2,
        random_seed: int | None = None,
    ) -> None:
        self.machine_id = machine_id
        self.machine_type = machine_type
        self.tool_wear_min = float(initial_tool_wear)
        self.wear_rate = wear_rate_per_reading
        self.step_count = 0
        self.generator = ScenarioGenerator(machine_type=machine_type, random_seed=random_seed)

    def generate_reading(
        self,
        scenario: OperatingScenario = OperatingScenario.NORMAL,
        timestamp: datetime | None = None,
    ) -> SensorReading:
        """Advance machine state by one tick and produce a validated SensorReading."""
        event_time = timestamp or datetime.now(timezone.utc)

        # Generate physics values
        values: SimulatedSensorValues = self.generator.generate(
            scenario=scenario,
            current_tool_wear=self.tool_wear_min,
            step_index=self.step_count,
        )

        # Update internal wear state
        self.tool_wear_min += self.wear_rate
        self.step_count += 1

        payload = {
            "machine_id": self.machine_id,
            "timestamp": event_time.isoformat(),
            "source": DataSource.SIMULATED_STREAM.value,
            "machine_type": self.machine_type.value,
            "air_temperature_k": values.air_temperature_k,
            "process_temperature_k": values.process_temperature_k,
            "rotational_speed_rpm": values.rotational_speed_rpm,
            "torque_nm": values.torque_nm,
            "tool_wear_min": values.tool_wear_min,
            "is_synthetic_metadata": False,  # Real-time event from machine
        }

        # Validate through Phase 1 contract
        outcome = validate_record(payload)
        if not isinstance(outcome, SensorReading):
            raise ValueError(f"Simulator generated invalid sensor reading: {outcome.errors}")

        return outcome


class MultiMachineSimulator:
    """Manages a fleet of simulated virtual machines."""

    def __init__(
        self,
        machine_ids: list[str] | None = None,
        scenario: OperatingScenario = OperatingScenario.NORMAL,
        interval_seconds: float = 2.0,
        random_seed: int = 42,
    ) -> None:
        machine_ids = machine_ids or ["MACHINE_001", "MACHINE_002", "MACHINE_003"]
        self.scenario = scenario
        self.interval_seconds = interval_seconds

        # Types distribution across machines (L, M, H)
        types_cycle = [MachineType.MEDIUM, MachineType.LOW, MachineType.HIGH]
        self.machines: dict[str, VirtualMachine] = {}

        for i, mid in enumerate(machine_ids):
            m_type = types_cycle[i % len(types_cycle)]
            seed = random_seed + (i * 100) if random_seed is not None else None
            init_wear = (i * 40.0) % 180.0
            self.machines[mid] = VirtualMachine(
                machine_id=mid,
                machine_type=m_type,
                initial_tool_wear=init_wear,
                random_seed=seed,
            )

    def set_scenario(self, scenario: OperatingScenario) -> None:
        """Dynamically update scenario for the whole fleet."""
        self.scenario = scenario
        logger.info("Fleet operating scenario updated to: %s", scenario.value)

    def stream_telemetry(
        self,
        max_events: int | None = None,
    ) -> Generator[SensorReading, None, None]:
        """Generate continuous telemetry stream across all machines."""
        events_emitted = 0
        machine_list = list(self.machines.values())

        while True:
            for machine in machine_list:
                reading = machine.generate_reading(scenario=self.scenario)
                yield reading
                events_emitted += 1

                if max_events is not None and events_emitted >= max_events:
                    return

            if self.interval_seconds > 0:
                time.sleep(self.interval_seconds)
