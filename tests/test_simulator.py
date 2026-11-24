"""Tests for Phase 6 multi-machine simulator, Kinesis producer, and Lambda consumers."""

from __future__ import annotations

import base64
import importlib
import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Use importlib because 'lambda' is a reserved Python keyword
archive_module = importlib.import_module("aws.lambda.archive_consumer")
stream_module = importlib.import_module("aws.lambda.stream_consumer")

archive_handler = archive_module.handler
stream_handler = stream_module.handler
from predictive_maintenance.schemas.sensor_schema import DataSource, MachineType, SensorReading
from predictive_maintenance.simulator.kinesis_producer import KinesisProducer, LocalMockKinesisStream
from predictive_maintenance.simulator.machine_scenarios import OperatingScenario, ScenarioGenerator
from predictive_maintenance.simulator.sensor_simulator import MultiMachineSimulator, VirtualMachine


# -------------------------------------------------------- Scenario Generator #


class TestScenarioGenerator:
    def test_normal_scenario_produces_valid_physics(self):
        gen = ScenarioGenerator(MachineType.MEDIUM, random_seed=42)
        vals = gen.generate(OperatingScenario.NORMAL)

        assert 295.0 <= vals.air_temperature_k <= 304.5
        assert vals.process_temperature_k >= vals.air_temperature_k
        assert 1300.0 <= vals.rotational_speed_rpm <= 1800.0
        assert 25.0 <= vals.torque_nm <= 55.0

    def test_high_risk_scenario_produces_severe_operating_stress(self):
        gen = ScenarioGenerator(MachineType.LOW, random_seed=42)
        # Step 0 triggers Overstrain
        vals = gen.generate(OperatingScenario.HIGH_RISK, current_tool_wear=210.0, step_index=0)
        assert vals.torque_nm >= 60.0
        assert vals.tool_wear_min >= 200.0


# --------------------------------------------------------- Virtual Machine #


class TestVirtualMachine:
    def test_machine_generates_valid_sensor_reading(self):
        vm = VirtualMachine(machine_id="TEST_001", machine_type=MachineType.HIGH, random_seed=42)
        reading = vm.generate_reading(OperatingScenario.NORMAL)

        assert isinstance(reading, SensorReading)
        assert reading.machine_id == "TEST_001"
        assert reading.machine_type == MachineType.HIGH
        assert reading.source == DataSource.SIMULATED_STREAM
        assert reading.is_synthetic_metadata is False

    def test_tool_wear_accumulates_monotonically(self):
        vm = VirtualMachine(machine_id="TEST_001", initial_tool_wear=10.0, wear_rate_per_reading=1.0)
        r1 = vm.generate_reading(OperatingScenario.NORMAL)
        r2 = vm.generate_reading(OperatingScenario.NORMAL)
        assert r2.tool_wear_min > r1.tool_wear_min


# ------------------------------------------------ Multi-Machine Simulator #


class TestMultiMachineSimulator:
    def test_multi_machine_stream(self):
        simulator = MultiMachineSimulator(
            machine_ids=["M1", "M2"],
            scenario=OperatingScenario.NORMAL,
            interval_seconds=0,
            random_seed=42,
        )
        readings = list(simulator.stream_telemetry(max_events=4))

        assert len(readings) == 4
        assert {r.machine_id for r in readings} == {"M1", "M2"}
        assert all(isinstance(r, SensorReading) for r in readings)


# ------------------------------------------------------- Kinesis Producer #


class TestKinesisProducer:
    def test_local_mock_stream(self):
        mock_stream = LocalMockKinesisStream(stream_name="test-stream")
        vm = VirtualMachine("M1", random_seed=42)
        reading = vm.generate_reading()

        res = mock_stream.put_record(reading)
        assert res["SequenceNumber"] == "1"
        assert len(mock_stream.events) == 1

        drained = mock_stream.consume_all()
        assert len(drained) == 1
        assert len(mock_stream.events) == 0

    def test_kinesis_producer_with_mock_boto(self):
        mock_boto = MagicMock()
        mock_boto.put_record.return_value = {"SequenceNumber": "100", "ShardId": "shardId-0"}
        producer = KinesisProducer(stream_name="test-stream", kinesis_client=mock_boto)

        vm = VirtualMachine("M1", random_seed=42)
        reading = vm.generate_reading()
        res = producer.put_record(reading)

        assert res["SequenceNumber"] == "100"
        mock_boto.put_record.assert_called_once()


# ------------------------------------------------------- Lambda Consumers #


class TestLambdaConsumers:
    @pytest.fixture
    def sample_kinesis_event(self):
        vm = VirtualMachine("MACHINE_001", random_seed=42)
        reading = vm.generate_reading(OperatingScenario.NORMAL)
        payload_bytes = reading.model_dump_json().encode("utf-8")
        b64_data = base64.b64encode(payload_bytes).decode("utf-8")

        return {
            "Records": [
                {
                    "kinesis": {
                        "sequenceNumber": "1",
                        "partitionKey": "MACHINE_001",
                        "data": b64_data,
                    }
                }
            ]
        }

    def test_stream_consumer_handler(self, sample_kinesis_event):
        response = stream_handler(sample_kinesis_event)

        assert response["statusCode"] == 200
        assert response["processed_count"] == 1
        assert len(response["batchItemFailures"]) == 0
        pred = response["predictions"][0]
        assert pred["machine_id"] == "MACHINE_001"
        assert "failure_probability" in pred
        assert len(pred["top_contributing_features"]) > 0

    def test_archive_consumer_handler(self, sample_kinesis_event, monkeypatch):
        mock_s3 = MagicMock()
        monkeypatch.setattr("boto3.client", lambda svc: mock_s3)

        response = archive_handler(sample_kinesis_event)
        assert response["statusCode"] == 200
        assert response["archived_count"] == 1
        mock_s3.put_object.assert_called_once()
