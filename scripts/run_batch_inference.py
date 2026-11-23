#!/usr/bin/env python3
"""Execute batch inference on validated historical sensor records.

Reads validated records, computes predictions, and writes standardized
PredictionResult objects to data/processed/predictions/batch_predictions.jsonl.

Usage::

    python scripts/run_batch_inference.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Ensure src/ is importable
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from predictive_maintenance.schemas.sensor_schema import SensorReading
from predictive_maintenance.services.prediction_service import PredictionService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_batch_inference")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Batch Inference Pipeline")
    parser.add_argument(
        "--input-file",
        type=Path,
        default=_PROJECT_ROOT / "data" / "processed" / "validated" / "validated.jsonl",
        help="Path to validated sensor JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "data" / "processed" / "predictions",
        help="Directory to save batch predictions.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=_PROJECT_ROOT / "models" / "approved_model.joblib",
        help="Path to approved model artifact.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit for test runs")

    args = parser.parse_args()

    if not args.input_file.exists():
        logger.error("Validated records not found at %s. Run batch ingestion first.", args.input_file)
        sys.exit(1)

    logger.info("Initializing PredictionService with %s", args.model_path)
    service = PredictionService.from_local_model(args.model_path)

    logger.info("Reading sensor records from %s", args.input_file)
    readings: list[SensorReading] = []
    with args.input_file.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if args.limit and i >= args.limit:
                break
            readings.append(SensorReading.model_validate_json(line))

    logger.info("Running vectorized batch inference on %d records...", len(readings))
    predictions = service.predict_batch(readings, explain=False)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.output_dir / "batch_predictions.jsonl"
    with out_file.open("w", encoding="utf-8") as fh:
        for p in predictions:
            fh.write(p.model_dump_json() + "\n")

    # Risk level breakdown
    high_count = sum(1 for p in predictions if p.risk_level.value == "HIGH")
    med_count = sum(1 for p in predictions if p.risk_level.value == "MEDIUM")
    low_count = sum(1 for p in predictions if p.risk_level.value == "LOW")

    print("\n" + "=" * 60)
    print(f"Batch Inference Complete: {len(predictions)} records processed")
    print(f"Predictions saved to: {out_file}")
    print(f"Risk Breakdown: HIGH={high_count}, MEDIUM={med_count}, LOW={low_count}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
