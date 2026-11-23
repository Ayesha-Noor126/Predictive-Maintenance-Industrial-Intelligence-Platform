#!/usr/bin/env python3
"""Run Phase 3 Feature Engineering pipeline on validated records.

Transforms validated records into model-ready features and saves as Parquet:
  - Locally: data/processed/features/features.parquet
  - Optionally S3: s3://<bucket>/processed/features/features.parquet

Usage::

    # Local mode
    python scripts/run_feature_pipeline.py

    # S3 sync mode
    python scripts/run_feature_pipeline.py --upload-s3 --bucket pm-data-lake-dev-2026
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd

# Ensure src/ is importable
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from predictive_maintenance.processing.data_cleaning import assess_data_quality, clean_sensor_data
from predictive_maintenance.processing.feature_engineering import transform_features
from predictive_maintenance.storage.local_storage import LocalDataLakeStorage
from predictive_maintenance.storage.s3_storage import S3DataLakeStorage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_feature_pipeline")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run feature engineering pipeline.")
    parser.add_argument(
        "--input-file",
        type=Path,
        default=_PROJECT_ROOT / "data" / "processed" / "validated" / "validated.jsonl",
        help="Path to validated sensor JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "data",
        help="Root output directory for local data lake.",
    )
    parser.add_argument(
        "--upload-s3",
        action="store_true",
        help="Upload features Parquet to S3.",
    )
    parser.add_argument(
        "--bucket",
        type=str,
        default=os.environ.get("S3_BUCKET_NAME", ""),
        help="Target S3 bucket name.",
    )

    args = parser.parse_args()

    if not args.input_file.exists():
        logger.error("Input validated records file not found at %s. Run batch ingestion first.", args.input_file)
        sys.exit(1)

    logger.info("Loading validated records from %s", args.input_file)
    df = pd.read_json(args.input_file, lines=True)
    logger.info("Loaded %d records", len(df))

    # Step 1: Quality assessment
    quality_report = assess_data_quality(df)
    logger.info("Data Quality Report: %s", quality_report)

    # Step 2: Data cleaning
    cleaned_df = clean_sensor_data(df)

    # Step 3: Feature Engineering
    features_df = transform_features(cleaned_df)
    logger.info(
        "Engineered %d features for %d records: %s",
        len(features_df.columns),
        len(features_df),
        list(features_df.columns),
    )

    # Step 4: Write Parquet
    storage = LocalDataLakeStorage(args.output_dir)
    features_path = storage.write_features(features_df)
    print("\n" + "=" * 60)
    print(f"Feature Engineering Complete: {len(features_df)} rows × {len(features_df.columns)} columns")
    print(f"Features saved to: {features_path}")
    print("=" * 60 + "\n")

    if args.upload_s3:
        if not args.bucket:
            logger.error("S3 upload requested but no bucket specified.")
            sys.exit(1)
        logger.info("Uploading features Parquet to S3: %s", args.bucket)
        s3_storage = S3DataLakeStorage(bucket_name=args.bucket)
        uri = s3_storage.upload_features(features_path)
        print("=" * 60)
        print(f"S3 Upload Complete: {uri}")
        print("=" * 60)


if __name__ == "__main__":
    main()
