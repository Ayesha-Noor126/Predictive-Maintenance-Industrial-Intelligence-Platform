"""AWS Glue ETL Batch Job for Data Cleaning & Feature Engineering.

This script runs on AWS Glue (Spark / Python Shell) to transform raw validated
batch records into cleaned, model-ready feature sets in S3 (Parquet format).

It applies the exact same transformations as the local Python pipeline:
  1. Reads validated records from s3://<bucket>/processed/validated/
  2. Cleans data and performs quality checks
  3. Computes derived physical domain features and one-hot encodings
  4. Writes output to s3://<bucket>/processed/features/features.parquet
"""

from __future__ import annotations

import argparse
import sys
from io import BytesIO

import boto3
import pandas as pd

from predictive_maintenance.processing.data_cleaning import assess_data_quality, clean_sensor_data
from predictive_maintenance.processing.feature_engineering import transform_features


def run_glue_etl(s3_bucket: str, input_prefix: str, output_prefix: str) -> None:
    """Execute the Glue ETL batch transformation."""
    s3 = boto3.client("s3")
    print(f"Starting Glue ETL on bucket: {s3_bucket}")

    # Read validated JSONL from S3
    input_key = f"{input_prefix}/validated.jsonl"
    print(f"Reading input from s3://{s3_bucket}/{input_key}")
    response = s3.get_object(Bucket=s3_bucket, Key=input_key)
    df = pd.read_json(BytesIO(response["Body"].read()), lines=True)
    print(f"Loaded {len(df)} records from S3")

    # Data Quality Assessment & Cleaning
    quality_report = assess_data_quality(df)
    print(f"Data Quality Assessment: {quality_report}")
    cleaned_df = clean_sensor_data(df)

    # Feature Engineering (shared transformation)
    features_df = transform_features(cleaned_df)
    print(f"Engineered {len(features_df.columns)} features: {list(features_df.columns)}")

    # Write Parquet to S3
    output_key = f"{output_prefix}/features.parquet"
    out_buffer = BytesIO()
    features_df.to_parquet(out_buffer, index=False, engine="pyarrow")
    out_buffer.seek(0)

    print(f"Writing Parquet to s3://{s3_bucket}/{output_key}")
    s3.put_object(Bucket=s3_bucket, Key=output_key, Body=out_buffer.getvalue())
    print("Glue ETL job completed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AWS Glue Batch ETL Job")
    parser.add_argument("--s3-bucket", required=True, help="S3 bucket name")
    parser.add_argument("--input-prefix", default="processed/validated", help="S3 input prefix")
    parser.add_argument("--output-prefix", default="processed/features", help="S3 output prefix")

    args = parser.parse_args()
    run_glue_etl(args.s3_bucket, args.input_prefix, args.output_prefix)
