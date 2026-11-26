"""AWS CDK Infrastructure as Code stack for Predictive Maintenance Platform.

Defines the complete AWS infrastructure stack:
  - Amazon S3 Data Lake (raw, processed, features, lambda code, athena results)
  - Amazon Kinesis Data Streams (pm-sensor-stream)
  - Amazon DynamoDB Table (pm-predictions with GSI RiskLevelIndex & TTL expires_at)
  - Amazon SNS Topic (pm-alerts)
  - AWS Lambda Consumers (pm-stream-consumer & pm-archive-consumer)
  - Event Source Mappings (Kinesis to Lambdas)
  - CloudWatch Alarms & Operations Dashboard
"""

from __future__ import annotations

import os
from aws_cdk import (
    Duration,
    RemovalPolicy,
    Stack,
    aws_cloudwatch as cloudwatch,
    aws_dynamodb as dynamodb,
    aws_iam as iam,
    aws_kinesis as kinesis,
    aws_lambda as lambda_,
    aws_lambda_event_sources as event_sources,
    aws_s3 as s3,
    aws_sns as sns,
)
from constructs import Construct


class PredictiveMaintenanceStack(Stack):
    """Production CDK Stack for Industrial Predictive Maintenance Platform."""

    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # ---------------------------------------------------------------------
        # 1. S3 Data Lake
        # ---------------------------------------------------------------------
        data_lake_bucket = s3.Bucket(
            self,
            "PMDataLakeBucket",
            bucket_name=os.environ.get("S3_BUCKET_NAME", "pm-data-lake-dev-20260"),
            versioned=True,
            encryption=s3.BucketEncryption.S3_MANAGED,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            removal_policy=RemovalPolicy.RETAIN,
        )

        # ---------------------------------------------------------------------
        # 2. Amazon Kinesis Data Stream
        # ---------------------------------------------------------------------
        sensor_stream = kinesis.Stream(
            self,
            "PMSensorStream",
            stream_name="pm-sensor-stream",
            shard_count=1,
            retention_period=Duration.hours(24),
            encryption=kinesis.StreamEncryption.MANAGED,
        )

        # ---------------------------------------------------------------------
        # 3. Amazon DynamoDB Prediction History Hot Store
        # ---------------------------------------------------------------------
        predictions_table = dynamodb.Table(
            self,
            "PMPredictionsTable",
            table_name="pm-predictions",
            partition_key=dynamodb.Attribute(name="machine_id", type=dynamodb.AttributeType.STRING),
            sort_key=dynamodb.Attribute(name="timestamp", type=dynamodb.AttributeType.STRING),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            time_to_live_attribute="expires_at",
            removal_policy=RemovalPolicy.RETAIN,
        )

        predictions_table.add_global_secondary_index(
            index_name="RiskLevelIndex",
            partition_key=dynamodb.Attribute(name="risk_level", type=dynamodb.AttributeType.STRING),
            sort_key=dynamodb.Attribute(name="timestamp", type=dynamodb.AttributeType.STRING),
            projection_type=dynamodb.ProjectionType.ALL,
        )

        # ---------------------------------------------------------------------
        # 4. Amazon SNS Alert Topic
        # ---------------------------------------------------------------------
        alerts_topic = sns.Topic(
            self,
            "PMAlertsTopic",
            topic_name="pm-alerts",
            display_name="Predictive Maintenance Urgent Incident Alerts",
        )

        # ---------------------------------------------------------------------
        # 5. AWS Lambda Consumer Roles & Functions
        # ---------------------------------------------------------------------
        # Stream Consumer Role
        stream_role = iam.Role(
            self,
            "PMStreamConsumerRole",
            role_name="pm-lambda-predict-role-cdk",
            assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaBasicExecutionRole"),
                iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaKinesisExecutionRole"),
            ],
        )

        predictions_table.grant_read_write_data(stream_role)
        alerts_topic.grant_publish(stream_role)
        data_lake_bucket.grant_put(stream_role, "processed/predictions/*")

        # Stream Consumer Function
        stream_consumer_fn = lambda_.Function(
            self,
            "PMStreamConsumerFunction",
            function_name="pm-stream-consumer",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="lambda_function.handler",
            code=lambda_.Code.from_bucket(data_lake_bucket, "lambda/pm-stream-consumer.zip"),
            memory_size=256,
            timeout=Duration.seconds(60),
            role=stream_role,
            environment={
                "DYNAMODB_TABLE": predictions_table.table_name,
                "SNS_TOPIC_ARN": alerts_topic.topic_arn,
                "S3_BUCKET_NAME": data_lake_bucket.bucket_name,
                "ALERT_COOLDOWN_SECONDS": "300",
            },
        )

        # Kinesis Event Source Mapping for Stream Consumer
        stream_consumer_fn.add_event_source(
            event_sources.KinesisEventSource(
                sensor_stream,
                starting_position=lambda_.StartingPosition.LATEST,
                batch_size=10,
                max_batching_window=Duration.seconds(5),
                bisect_batch_on_error=True,
                report_batch_item_failures=True,
            )
        )

        # Archive Consumer Function
        archive_consumer_fn = lambda_.Function(
            self,
            "PMArchiveConsumerFunction",
            function_name="pm-archive-consumer",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="lambda_function.handler",
            code=lambda_.Code.from_bucket(data_lake_bucket, "lambda/pm-archive-consumer.zip"),
            memory_size=128,
            timeout=Duration.seconds(120),
            environment={
                "S3_BUCKET_NAME": data_lake_bucket.bucket_name,
            },
        )
        data_lake_bucket.grant_put(archive_consumer_fn, "raw/events/*")

        archive_consumer_fn.add_event_source(
            event_sources.KinesisEventSource(
                sensor_stream,
                starting_position=lambda_.StartingPosition.LATEST,
                batch_size=100,
                max_batching_window=Duration.seconds(10),
            )
        )

        # ---------------------------------------------------------------------
        # 6. CloudWatch Alarms & Monitoring
        # ---------------------------------------------------------------------
        cloudwatch.Alarm(
            self,
            "PMStreamConsumerErrorAlarm",
            alarm_name="pm-stream-consumer-errors",
            metric=stream_consumer_fn.metric_errors(period=Duration.minutes(5)),
            threshold=1,
            evaluation_periods=1,
            comparison_operator=cloudwatch.ComparisonOperator.GREATER_THAN_OR_EQUAL_TO_THRESHOLD,
            treat_missing_data=cloudwatch.TreatMissingData.NOT_BREACHING,
        )
