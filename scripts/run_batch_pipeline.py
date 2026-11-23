#!/usr/bin/env python3
"""Execute the full batch ingestion pipeline and optionally upload artifacts to S3.

Usage::

    # Local mode (only writes to data/processed/)
    python scripts/run_batch_pipeline.py

    # AWS mode (ingests and uploads to S3 bucket)
    python scripts/run_batch_pipeline.py --upload-s3 --bucket pm-data-lake-dev-2026
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# Ensure src/ is importable
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from predictive_maintenance.ingestion.batch_ingestion import run_batch_ingestion
from predictive_maintenance.storage.s3_storage import S3DataLakeStorage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_batch_pipeline")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batch ingestion and optional S3 sync.")
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=_PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv",
        help="Path to the raw AI4I CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "data",
        help="Root output directory for the local data lake.",
    )
    parser.add_argument(
        "--upload-s3",
        action="store_true",
        help="Upload validated outputs and raw data to S3.",
    )
    parser.add_argument(
        "--bucket",
        type=str,
        default=os.environ.get("S3_BUCKET_NAME", ""),
        help="Target S3 bucket name (or set via S3_BUCKET_NAME env var).",
    )

    args = parser.parse_args()

    if not args.csv_path.exists():
        logger.error("Raw CSV file not found at %s", args.csv_path)
        sys.exit(1)

    logger.info("Starting batch ingestion pipeline...")
    report = run_batch_ingestion(csv_path=args.csv_path, output_dir=args.output_dir)
    print("\n" + "=" * 60)
    print(f"Ingestion Summary: {report}")
    print(f"Validated records: {report.validated_path}")
    print(f"Labels:            {report.labels_path}")
    print("=" * 60 + "\n")

    if args.upload_s3:
        if not args.bucket:
            logger.error("S3 upload requested but no --bucket provided or S3_BUCKET_NAME set.")
            sys.exit(1)

        logger.info("Uploading artifacts to S3 bucket: %s", args.bucket)
        s3_storage = S3DataLakeStorage(bucket_name=args.bucket)
        uris = s3_storage.upload_batch_artifacts(report, raw_csv_path=args.csv_path)

        print("=" * 60)
        print("S3 Upload Complete:")
        for kind, uri in uris.items():
            print(f"  {kind.upper():<10} -> {uri}")
        print("=" * 60)


if __name__ == "__main__":
    main()
