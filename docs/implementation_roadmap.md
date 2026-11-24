# Implementation Roadmap (beginner-friendly)

Rule: finish and test each phase locally before touching the next. Do the AWS setup only when its phase needs it.

## One-time setup (do now, free)

1. Install Python 3.11+, Git, VS Code (extensions: Python, Pylance).done 
2. Create a GitHub repo and push this project.
3. Create an AWS account, then **immediately**:
   - Turn on MFA for the root user, and stop using root for daily work.
   - Create an IAM Identity Center (SSO) user or an IAM user with admin *for yourself only* (not for the app).
   - Set a **monthly budget alert** (AWS Budgets, for example $20) with email notification.
4. Install AWS CLI v2, then `aws configure sso --profile pm-dev` and `aws sts get-caller-identity --profile pm-dev`.
5. Pick one region and use it for everything (for example `us-east-1`). Confirm Bedrock model access is available there.

## AWS concepts in plain words

| Service | Think of it as | Used for |
|---|---|---|
| S3 | Folders in the cloud | Raw, processed, features, outputs, manuals |
| IAM | Permission rules | Which service/person may do what |
| Glue | Managed Python/Spark job runner | Cloud version of your pandas ETL |
| Kinesis Data Streams | A conveyor belt of events | Sensor events in motion |
| Lambda | Code that runs per event | Validate, featurize, call model |
| SageMaker | Managed ML training and hosting | Train, register, deploy the model |
| Bedrock + Knowledge Base | Hosted LLM plus document search | Manual/SOP-based explanations |
| DynamoDB | Fast key-value database | Prediction history |
| SNS | Email/SMS notifications | High-risk alerts |
| CloudWatch | Logs and metrics | Monitoring |
| CDK | Infrastructure as Python code | Repeatable deployment |

## Phases

| Phase | Do this | AWS needed? | Cost risk |
|---|---|---|---|
| 1 | Schemas, validation, tests (**done**) | No | None |
| 2 | Profile AI4I CSV, CSV adapter, validate, local data lake, S3 upload (**done** — 53 tests) | S3 at the end | Negligible |
| 3 | Cleaning, shared feature engineering, Parquet, Glue ETL (**done** — 67 tests) | Glue at the end | Low |
| 4 | Train locally with scikit-learn (LogReg, RandomForest, XGBoost), PR-AUC, threshold tuning, SHAP (**done** — 75 tests) | No | None |
| 5 | Prediction service & FastAPI API (real-time + batch inference, SHAP, failure modes) (**done** — 87 tests) | Later | None locally |
| 6 | Multi-machine simulator, Kinesis producer, Lambda consumers, S3 archival (**done** — 96 tests) | Yes | Low, if cleaned up |
| 7 | Rule engine, then Knowledge Base and Bedrock | Yes | **OpenSearch Serverless is costly** |
| 8 | DynamoDB, SNS, Grafana, CloudWatch | Yes | **Managed Grafana has per-user fees** |
| 9 | CDK, least-privilege IAM, end-to-end test, teardown guide | Yes | **SageMaker endpoint bills per hour** |

## Cost guardrails

- Develop everything in local mode (`PM_RUN_MODE=local`); use AWS only for integration checks.
- Delete the SageMaker endpoint, OpenSearch Serverless collection, and Grafana workspace after each demo session.
- Check the Billing console after every AWS session.

## Architecture trade-offs flagged for later

1. **SageMaker real-time endpoint for batch inference** works for 10k rows but is not the cheapest option;
   a local or Batch Transform path behind the same interface is a reasonable alternative (decide in Phase 5).
2. **Bedrock Knowledge Base default vector store is OpenSearch Serverless** and has a significant minimum cost.
   Alternatives exist; decide in Phase 7 with current pricing.
3. **Grafana cannot read DynamoDB directly**, so Phase 8 needs a small query API, or use Athena over S3 for history.
