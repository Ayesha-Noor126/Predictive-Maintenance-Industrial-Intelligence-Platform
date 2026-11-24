"""Sensor simulator package."""

from predictive_maintenance.simulator.kinesis_producer import KinesisProducer, LocalMockKinesisStream
from predictive_maintenance.simulator.machine_scenarios import OperatingScenario, ScenarioGenerator
from predictive_maintenance.simulator.sensor_simulator import MultiMachineSimulator, VirtualMachine

__all__ = [
    "OperatingScenario",
    "ScenarioGenerator",
    "VirtualMachine",
    "MultiMachineSimulator",
    "KinesisProducer",
    "LocalMockKinesisStream",
]
