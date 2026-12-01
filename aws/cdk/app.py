"""AWS CDK Infrastructure as Code stack for Predictive Maintenance & Industrial SCADA Platform.

Provisions the public cloud hosting environment for the Aerodyne Industrial SCADA Console
and integrates seamlessly with existing provisioned AWS resources:
  - Amazon S3 Data Lake (pm-data-lake-dev-20260)
  - Amazon Kinesis Data Stream (pm-sensor-stream)
  - Amazon DynamoDB Table (pm-predictions)
  - Amazon SNS Incident Alert Topic (pm-alerts)
  - AWS Lambda Consumers (pm-stream-consumer & pm-archive-consumer)
  - Dedicated Elastic IP & Public Web Hosting for FastAPI Dashboard & APIs
  - Least-Privilege IAM Roles & Security Groups
"""

from __future__ import annotations

import os
from aws_cdk import (
    App,
    CfnOutput,
    Duration,
    Environment,
    Stack,
    aws_cloudwatch as cloudwatch,
    aws_dynamodb as dynamodb,
    aws_ec2 as ec2,
    aws_iam as iam,
    aws_kinesis as kinesis,
    aws_lambda as lambda_,
    aws_s3 as s3,
    aws_sns as sns,
)
from constructs import Construct

ACCOUNT_ID = os.environ.get("CDK_DEFAULT_ACCOUNT", "299324001845")
REGION = os.environ.get("CDK_DEFAULT_REGION", "us-east-1")


class AerodynePlatformDeploymentStack(Stack):
    """Production CDK Stack for Aerodyne Predictive Maintenance SCADA Console."""

    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # ---------------------------------------------------------------------
        # 1. Integrate Existing AWS Infrastructure (No Duplicates)
        # ---------------------------------------------------------------------
        # S3 Data Lake
        data_lake_bucket = s3.Bucket.from_bucket_name(
            self,
            "ExistingDataLakeBucket",
            bucket_name=os.environ.get("S3_BUCKET_NAME", "pm-data-lake-dev-20260"),
        )

        # Amazon Kinesis Sensor Stream
        sensor_stream = kinesis.Stream.from_stream_arn(
            self,
            "ExistingSensorStream",
            stream_arn=f"arn:aws:kinesis:{self.region}:{self.account}:stream/pm-sensor-stream",
        )

        # Amazon DynamoDB Hot Store Table
        predictions_table = dynamodb.Table.from_table_name(
            self,
            "ExistingPredictionsTable",
            table_name="pm-predictions",
        )

        # Amazon SNS Alerts Topic
        alerts_topic = sns.Topic.from_topic_arn(
            self,
            "ExistingAlertsTopic",
            topic_arn=f"arn:aws:sns:{self.region}:{self.account}:pm-alerts",
        )

        # ---------------------------------------------------------------------
        # 2. Public Networking & Security Group
        # ---------------------------------------------------------------------
        # Lookup account's default VPC
        vpc = ec2.Vpc.from_lookup(self, "DefaultVPC", is_default=True)

        # Security group allowing public inbound HTTP (80 & 8000)
        dashboard_sg = ec2.SecurityGroup(
            self,
            "AerodyneDashboardSG",
            vpc=vpc,
            security_group_name="pm-aerodyne-dashboard-sg",
            description="Aerodyne SCADA Console public access security group",
            allow_all_outbound=True,
        )

        dashboard_sg.add_ingress_rule(
            ec2.Peer.any_ipv4(),
            ec2.Port.tcp(80),
            "Allow HTTP web console traffic from anywhere",
        )
        dashboard_sg.add_ingress_rule(
            ec2.Peer.any_ipv4(),
            ec2.Port.tcp(8000),
            "Allow FastAPI uvicorn direct port from anywhere",
        )

        # ---------------------------------------------------------------------
        # 3. Least-Privilege IAM Instance Profile (Zero Hardcoded Secrets)
        # ---------------------------------------------------------------------
        instance_role = iam.Role(
            self,
            "AerodyneConsoleInstanceRole",
            role_name="pm-aerodyne-console-instance-role",
            assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
            description="IAM role for Aerodyne SCADA console instance to access AWS services",
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSSMManagedInstanceCore"),
            ],
        )

        # Grant fine-grained permissions to integrated services
        predictions_table.grant_read_write_data(instance_role)
        sensor_stream.grant_write(instance_role)
        alerts_topic.grant_publish(instance_role)
        data_lake_bucket.grant_read_write(instance_role)

        instance_role.add_to_policy(
            iam.PolicyStatement(
                actions=[
                    "kinesis:DescribeStreamSummary",
                    "kinesis:ListStreams",
                    "dynamodb:DescribeTable",
                    "sns:ListTopics",
                    "cloudwatch:PutMetricData",
                    "cloudwatch:GetMetricData",
                    "logs:CreateLogGroup",
                    "logs:CreateLogStream",
                    "logs:PutLogEvents",
                ],
                resources=["*"],
            )
        )

        # ---------------------------------------------------------------------
        # 4. EC2 Compute Instance & UserData Provisioning
        # ---------------------------------------------------------------------
        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            "#!/bin/bash",
            "set -ex",
            "exec > >(tee /var/log/aerodyne-setup.log|logger -t aerodyne-setup -s 2>/dev/console) 2>&1",
            "echo '=== [1/5] Updating packages and installing prerequisites ==='",
            "export DEBIAN_FRONTEND=noninteractive",
            "apt-get update -y",
            "apt-get install -y python3-pip python3-venv git curl unzip iptables iptables-persistent net-tools",
            "curl -s \"https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip\" -o \"/tmp/awscliv2.zip\"",
            "unzip -q /tmp/awscliv2.zip -d /tmp",
            "/tmp/aws/install --update || true",
            "",
            "echo '=== [2/5] Deploying application artifacts from S3 ==='",
            "mkdir -p /opt/aerodyne",
            "cd /opt/aerodyne",
            "/usr/local/bin/aws s3 cp s3://pm-data-lake-dev-20260/deploy/aerodyne-app.tar.gz /opt/aerodyne/app.tar.gz --region us-east-1",
            "tar -xzf app.tar.gz",
            "",
            "echo '=== [3/5] Setting up Python virtual environment and dependencies ==='",
            "python3 -m venv /opt/aerodyne/.venv",
            "/opt/aerodyne/.venv/bin/pip install --upgrade pip setuptools wheel",
            "/opt/aerodyne/.venv/bin/pip install -r requirements.txt",
            "/opt/aerodyne/.venv/bin/pip install -e .",
            "",
            "echo '=== [4/5] Configuring production environment ==='",
            "cat << 'EOF' > /opt/aerodyne/.env",
            "PM_RUN_MODE=aws",
            "AWS_DEFAULT_REGION=us-east-1",
            "AWS_REGION=us-east-1",
            "S3_BUCKET_NAME=pm-data-lake-dev-20260",
            "KINESIS_STREAM_NAME=pm-sensor-stream",
            "DYNAMODB_TABLE=pm-predictions",
            "SNS_TOPIC_ARN=arn:aws:sns:us-east-1:299324001845:pm-alerts",
            "PORT=8000",
            "EOF",
            "",
            "# Forward port 80 to port 8000 for standard web traffic",
            "iptables -t nat -A PREROUTING -p tcp --dport 80 -j REDIRECT --to-port 8000",
            "echo iptables-persistent iptables-persistent/autosave_v4 boolean true | debconf-set-selections",
            "echo iptables-persistent iptables-persistent/autosave_v6 boolean true | debconf-set-selections",
            "netfilter-persistent save || true",
            "",
            "echo '=== [5/5] Creating systemd service for 24/7 background uptime ==='",
            "cat << 'EOF' > /etc/systemd/system/aerodyne-console.service",
            "[Unit]",
            "Description=Aerodyne Industrial SCADA Console & Predictive Intelligence API",
            "After=network.target",
            "",
            "[Service]",
            "Type=simple",
            "User=root",
            "WorkingDirectory=/opt/aerodyne",
            "EnvironmentFile=/opt/aerodyne/.env",
            "Environment=\"PYTHONPATH=/opt/aerodyne/src\"",
            "ExecStart=/opt/aerodyne/.venv/bin/python -m uvicorn predictive_maintenance.api.app:app --host 0.0.0.0 --port 8000 --workers 1",
            "Restart=always",
            "RestartSec=5",
            "",
            "[Install]",
            "WantedBy=multi-user.target",
            "EOF",
            "",
            "systemctl daemon-reload",
            "systemctl enable aerodyne-console.service",
            "systemctl start aerodyne-console.service",
            "echo '=== Aerodyne Industrial SCADA Console deployed successfully ==='",
        )

        # Ubuntu 24.04 LTS (Noble Numbat) AMI
        machine_image = ec2.GenericLinuxImage({
            "us-east-1": "ami-0b9493369813fed42",
        })

        console_instance = ec2.Instance(
            self,
            "AerodyneConsoleInstance",
            instance_name="pm-aerodyne-scada-console",
            instance_type=ec2.InstanceType("t3.small"),
            machine_image=machine_image,
            vpc=vpc,
            vpc_subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PUBLIC),
            security_group=dashboard_sg,
            role=instance_role,
            user_data=user_data,
            block_devices=[
                ec2.BlockDevice(
                    device_name="/dev/sda1",
                    volume=ec2.BlockDeviceVolume.ebs(
                        volume_size=20,
                        volume_type=ec2.EbsDeviceVolumeType.GP3,
                        encrypted=True,
                    ),
                )
            ],
        )

        # Dedicated Static Elastic IP for permanent public URL
        elastic_ip = ec2.CfnEIP(
            self,
            "AerodyneConsoleEIP",
            domain="vpc",
            tags=[{"key": "Name", "value": "pm-aerodyne-console-eip"}],
        )

        ec2.CfnEIPAssociation(
            self,
            "AerodyneConsoleEIPAssoc",
            instance_id=console_instance.instance_id,
            allocation_id=elastic_ip.attr_allocation_id,
        )

        # ---------------------------------------------------------------------
        # 5. CloudWatch Alarms & Health Monitoring
        # ---------------------------------------------------------------------
        cloudwatch.Alarm(
            self,
            "ConsoleStatusCheckFailedAlarm",
            alarm_name="pm-console-status-check-failed",
            metric=cloudwatch.Metric(
                namespace="AWS/EC2",
                metric_name="StatusCheckFailed",
                dimensions_map={"InstanceId": console_instance.instance_id},
                period=Duration.minutes(1),
                statistic="Maximum",
            ),
            threshold=1,
            evaluation_periods=2,
            comparison_operator=cloudwatch.ComparisonOperator.GREATER_THAN_OR_EQUAL_TO_THRESHOLD,
            treat_missing_data=cloudwatch.TreatMissingData.NOT_BREACHING,
        )

        # ---------------------------------------------------------------------
        # 6. Public Stack Outputs
        # ---------------------------------------------------------------------
        public_ip = elastic_ip.attr_public_ip

        CfnOutput(
            self,
            "DashboardPublicURL",
            value=f"http://{public_ip}/",
            description="🚀 Public Aerodyne Industrial SCADA Control Console",
        )

        CfnOutput(
            self,
            "APIDocsURL",
            value=f"http://{public_ip}/docs",
            description="Interactive OpenAPI Swagger Documentation",
        )

        CfnOutput(
            self,
            "PredictEndpoint",
            value=f"http://{public_ip}/predict",
            description="Real-Time Machine Failure Risk Prediction API (POST)",
        )

        CfnOutput(
            self,
            "RecommendEndpoint",
            value=f"http://{public_ip}/recommend",
            description="Deterministic SOP Maintenance Recommendation API (POST)",
        )

        CfnOutput(
            self,
            "HistoryEndpoint",
            value=f"http://{public_ip}/history",
            description="DynamoDB Hot Store Prediction History API (GET)",
        )

        CfnOutput(
            self,
            "PublicElasticIP",
            value=public_ip,
            description="Permanent Public Elastic IPv4 Address",
        )

        CfnOutput(
            self,
            "InstanceId",
            value=console_instance.instance_id,
            description="EC2 Console Instance ID",
        )


app = App()
AerodynePlatformDeploymentStack(
    app,
    "AerodynePlatformDeploymentStack",
    env=Environment(account=ACCOUNT_ID, region=REGION),
    description="Aerodyne Industrial SCADA Console & Public API Deployment Stack",
)
app.synth()
