"""Simulation Manager for orchestrating virtual fleets and telemetry streams.

Supports:
  - Managing an in-process background worker producing continuous telemetry.
  - Dynamically scaling the fleet size (e.g. 3, 5, 8, 10 machines).
  - Target routing: Direct Local (/predict) vs. AWS Kinesis (pm-sensor-stream).
  - Real-time status reporting (events count, frequency, machine states).
  - Single-event injection for manual scenario validation.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any

from predictive_maintenance.schemas.sensor_schema import DataSource, MachineType, SensorReading
from predictive_maintenance.simulator.kinesis_producer import KinesisProducer
from predictive_maintenance.simulator.machine_scenarios import OperatingScenario
from predictive_maintenance.simulator.sensor_simulator import MultiMachineSimulator

logger = logging.getLogger(__name__)


class SimulationManager:
    """Thread-safe controller for the multi-machine sensor simulator."""

    def __init__(
        self,
        default_fleet_size: int = 3,
        default_scenario: OperatingScenario = OperatingScenario.NORMAL,
        default_interval: float = 2.0,
        stream_name: str = "pm-sensor-stream",
    ) -> None:
        self.lock = threading.Lock()
        self.fleet_size = max(1, min(20, default_fleet_size))
        self.scenario = default_scenario
        self.interval_seconds = default_interval
        self.target = "local"  # "local" or "kinesis"
        self.stream_name = stream_name

        self._is_running = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

        self.events_emitted = 0
        self.last_event: dict[str, Any] | None = None
        self.recent_events: list[dict[str, Any]] = []

        self._producer: KinesisProducer | None = None
        self.machine_states: dict[str, dict[str, Any]] = {}
        self._init_simulator()

    def _init_simulator(self) -> None:
        machine_ids = [f"MACHINE_{i+1:03d}" for i in range(self.fleet_size)]
        self.simulator = MultiMachineSimulator(
            machine_ids=machine_ids,
            scenario=self.scenario,
            interval_seconds=self.interval_seconds,
        )
        now_iso = datetime.now(timezone.utc).isoformat()
        for mid, m in self.simulator.machines.items():
            if mid not in self.machine_states:
                self.machine_states[mid] = {
                    "machine_id": mid,
                    "machine_type": m.machine_type.value,
                    "tool_wear_min": round(m.tool_wear_min, 1),
                    "rotational_speed_rpm": 1520.0,
                    "torque_nm": 40.0,
                    "temp_diff_k": 10.0,
                    "risk_level": "LOW",
                    "failure_prob": 0.0012,
                    "possible_failure_modes": [],
                    "status": "HEALTHY",
                    "step_count": m.step_count,
                    "last_seen": now_iso,
                }

    def update_machine_prediction(self, machine_id: str, reading: SensorReading, pred: Any = None) -> None:
        """Update live telemetry and inference state for a specific machine."""
        with self.lock:
            state = self.machine_states.setdefault(machine_id, {})
            state["machine_id"] = machine_id
            state["machine_type"] = reading.machine_type.value
            state["tool_wear_min"] = round(reading.tool_wear_min, 1)
            state["rotational_speed_rpm"] = round(reading.rotational_speed_rpm, 1)
            state["torque_nm"] = round(reading.torque_nm, 1)
            state["temp_diff_k"] = round(reading.process_temperature_k - reading.air_temperature_k, 1)
            state["last_seen"] = reading.timestamp.isoformat()
            if pred:
                prob = getattr(pred, "failure_probability", 0.0)
                risk = getattr(pred, "risk_level", "LOW")
                modes = [m.value if hasattr(m, "value") else str(m) for m in getattr(pred, "possible_failure_modes", [])]
                state["failure_prob"] = float(prob)
                state["risk_level"] = risk.value if hasattr(risk, "value") else str(risk)
                state["possible_failure_modes"] = modes
                state["status"] = (
                    "CRITICAL" if state["risk_level"] == "HIGH"
                    else "WARNING" if state["risk_level"] == "MEDIUM"
                    else "HEALTHY"
                )

    def get_status(self) -> dict[str, Any]:
        """Return the current operational status of the simulator."""
        with self.lock:
            machines_info = []
            for mid in self.simulator.machines.keys():
                st = self.machine_states.get(mid)
                if st:
                    machines_info.append(dict(st))

            return {
                "is_running": self._is_running,
                "scenario": self.scenario.value,
                "interval_seconds": self.interval_seconds,
                "fleet_size": self.fleet_size,
                "target": self.target,
                "stream_name": self.stream_name,
                "events_emitted": self.events_emitted,
                "last_event_time": self.last_event.get("timestamp") if self.last_event else None,
                "machines": machines_info,
            }

    def configure(
        self,
        fleet_size: int | None = None,
        scenario: str | None = None,
        interval_seconds: float | None = None,
        target: str | None = None,
    ) -> dict[str, Any]:
        """Dynamically update simulator parameters."""
        with self.lock:
            reinit_needed = False

            if fleet_size is not None and 1 <= fleet_size <= 20:
                if fleet_size != self.fleet_size:
                    self.fleet_size = fleet_size
                    reinit_needed = True

            if scenario is not None:
                try:
                    scen_enum = OperatingScenario(scenario)
                    self.scenario = scen_enum
                    self.simulator.set_scenario(scen_enum)
                except ValueError:
                    logger.warning("Invalid scenario requested: %s", scenario)

            if interval_seconds is not None and 0.2 <= interval_seconds <= 30.0:
                self.interval_seconds = interval_seconds
                self.simulator.interval_seconds = interval_seconds

            if target in ("local", "kinesis"):
                self.target = target

            if reinit_needed:
                self._init_simulator()

        return self.get_status()

    def start(self, prediction_callback: Any = None) -> dict[str, Any]:
        """Start continuous background streaming thread."""
        with self.lock:
            if self._is_running:
                return self.get_status()

            self._is_running = True
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                args=(prediction_callback,),
                name="FleetSimulatorThread",
                daemon=True,
            )
            self._thread.start()
            logger.info(
                "Fleet Simulator started: %d machines, scenario=%s, target=%s, interval=%.1fs",
                self.fleet_size,
                self.scenario.value,
                self.target,
                self.interval_seconds,
            )

        return self.get_status()

    def stop(self) -> dict[str, Any]:
        """Stop continuous background streaming thread."""
        with self.lock:
            if not self._is_running:
                return self.get_status()

            self._is_running = False
            self._stop_event.set()

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)

        logger.info("Fleet Simulator stopped. Total events emitted: %d", self.events_emitted)
        return self.get_status()

    def inject_event(
        self,
        machine_id: str | None = None,
        scenario: str | None = None,
        target: str | None = None,
    ) -> SensorReading:
        """Generate and emit a single event immediately."""
        scen = OperatingScenario(scenario) if scenario else self.scenario
        dest = target or self.target

        with self.lock:
            mid = machine_id or list(self.simulator.machines.keys())[0]
            if mid not in self.simulator.machines:
                mid = list(self.simulator.machines.keys())[0]

            machine = self.simulator.machines[mid]
            reading = machine.generate_reading(scenario=scen)

            self.events_emitted += 1
            self.last_event = reading.model_dump(mode="json")
            self.recent_events.append(self.last_event)
            if len(self.recent_events) > 50:
                self.recent_events.pop(0)

        self.update_machine_prediction(mid, reading)

        # Publish to Kinesis if requested
        if dest == "kinesis":
            self._get_kinesis_producer().put_record(reading)
            logger.info("Injected event published to Kinesis: machine=%s", reading.machine_id)

        return reading

    def _get_kinesis_producer(self) -> KinesisProducer:
        if self._producer is None:
            self._producer = KinesisProducer(stream_name=self.stream_name)
        return self._producer

    def _run_loop(self, prediction_callback: Any = None) -> None:
        """Internal generator loop running on background thread."""
        while not self._stop_event.is_set():
            machines = list(self.simulator.machines.values())
            for machine in machines:
                if self._stop_event.is_set():
                    break

                try:
                    reading = machine.generate_reading(scenario=self.scenario)

                    with self.lock:
                        self.events_emitted += 1
                        event_dict = reading.model_dump(mode="json")
                        event_dict["target"] = self.target
                        self.last_event = event_dict
                        self.recent_events.append(event_dict)
                        if len(self.recent_events) > 50:
                            self.recent_events.pop(0)

                    # Route event based on target
                    if self.target == "kinesis":
                        try:
                            self._get_kinesis_producer().put_record(reading)
                        except Exception as exc:
                            logger.error("Simulator failed to put record to Kinesis: %s", exc)

                    # Trigger local prediction callback if supplied
                    if prediction_callback is not None:
                        try:
                            prediction_callback(reading, self.target)
                        except Exception as exc:
                            logger.error("Prediction callback error: %s", exc)

                except Exception as exc:
                    logger.error("Error generating reading for %s: %s", machine.machine_id, exc)

            # Sleep interval
            self._stop_event.wait(timeout=self.interval_seconds)


# Global singleton manager instance
_simulation_manager: SimulationManager | None = None


def get_simulation_manager() -> SimulationManager:
    """Retrieve or initialize the global SimulationManager."""
    global _simulation_manager
    if _simulation_manager is None:
        _simulation_manager = SimulationManager()
    return _simulation_manager
