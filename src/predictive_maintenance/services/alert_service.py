"""Alert service for notifications and high-risk equipment incident dispatch.

Supports:
  - Evaluating predictions against configurable high-risk thresholds
  - Cooldown and alert deduplication to prevent notification flooding
  - Structured notification payload formatting for operators & maintenance teams
  - Amazon SNS publishing (Topic: pm-alerts) and in-memory mock alerting
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from predictive_maintenance.schemas.prediction_schema import PredictionResult, RiskLevel

logger = logging.getLogger(__name__)


class AlertPayload:
    """Formatted alert incident payload."""

    def __init__(self, prediction: PredictionResult) -> None:
        self.machine_id = prediction.machine_id
        self.timestamp = prediction.timestamp.isoformat()
        self.risk_level = prediction.risk_level.value
        self.failure_probability = prediction.failure_probability
        self.possible_failure_modes = [m.value for m in prediction.possible_failure_modes]
        self.recommendations = (
            prediction.recommendation.rule_based_actions
            if prediction.recommendation
            else []
        )

    def to_subject(self) -> str:
        return f"[URGENT - {self.risk_level} RISK] Machine {self.machine_id} Failure Imminent"

    def to_message(self) -> str:
        rec_text = "\n".join(f"  - {r}" for r in self.recommendations) if self.recommendations else "  None specified."
        modes_text = ", ".join(self.possible_failure_modes) if self.possible_failure_modes else "Unspecified"

        return (
            f"PREDICTIVE MAINTENANCE ALERT\n"
            f"=============================\n"
            f"Machine ID          : {self.machine_id}\n"
            f"Detection Timestamp : {self.timestamp}\n"
            f"Risk Level          : {self.risk_level}\n"
            f"Failure Probability : {self.failure_probability:.1%}\n"
            f"Failure Modes       : {modes_text}\n\n"
            f"Recommended Maintenance Actions:\n"
            f"{rec_text}\n\n"
            f"Action Required: Inspect equipment immediately."
        )


class AlertService:
    """Evaluates prediction results and dispatches alerts with cooldown deduplication."""

    def __init__(
        self,
        topic_arn: str | None = None,
        sns_client: Any | None = None,
        cooldown_seconds: float = 300.0,
        high_risk_prob_threshold: float = 0.60,
    ) -> None:
        self.topic_arn = topic_arn
        self._sns = sns_client
        self.cooldown_seconds = cooldown_seconds
        self.high_risk_prob_threshold = high_risk_prob_threshold

        # In-memory tracking of machine alerts: machine_id -> last_alerted_unix_timestamp
        self._last_alerted: dict[str, float] = {}

    def is_alert_worthy(self, prediction: PredictionResult) -> bool:
        """Determine if a prediction crosses the threshold for alert dispatch."""
        if prediction.risk_level == RiskLevel.HIGH:
            return True
        if prediction.failure_probability >= self.high_risk_prob_threshold:
            return True
        return False

    def is_in_cooldown(self, machine_id: str, current_time: float | None = None) -> bool:
        """Check if an alert for this machine was recently dispatched within the cooldown window."""
        now = current_time if current_time is not None else time.time()
        last_time = self._last_alerted.get(machine_id)
        if last_time is None:
            return False
        return (now - last_time) < self.cooldown_seconds

    def evaluate_and_alert(
        self,
        prediction: PredictionResult,
        current_time: float | None = None,
    ) -> bool:
        """Evaluate a prediction, check cooldown, and dispatch alert if warranted.

        Returns True if an alert was actually sent, False otherwise.
        """
        if not self.is_alert_worthy(prediction):
            return False

        now = current_time if current_time is not None else time.time()
        if self.is_in_cooldown(prediction.machine_id, current_time=now):
            logger.info(
                "Alert suppressed for %s: in cooldown (cooldown=%ss)",
                prediction.machine_id,
                self.cooldown_seconds,
            )
            return False

        # Dispatch alert
        payload = AlertPayload(prediction)
        self._dispatch(payload)
        self._last_alerted[prediction.machine_id] = now
        logger.warning(
            "Alert DISPATCHED for machine=%s, prob=%.4f, risk=%s",
            prediction.machine_id,
            prediction.failure_probability,
            prediction.risk_level.value,
        )
        return True

    def _dispatch(self, payload: AlertPayload) -> None:
        """Send notification via SNS topic if configured."""
        if not self.topic_arn:
            logger.info("AlertService: No SNS topic configured. Alert payload logged locally.")
            return

        import boto3

        client = self._sns or boto3.client("sns", region_name="us-east-1")
        try:
            client.publish(
                TopicArn=self.topic_arn,
                Subject=payload.to_subject()[:100],  # SNS subject limit: 100 chars
                Message=payload.to_message(),
            )
        except Exception as exc:
            logger.error("Failed to publish SNS alert for %s: %s", payload.machine_id, exc)
            raise


class LocalMockAlertService(AlertService):
    """In-memory alert service for offline testing and verification."""

    def __init__(self, cooldown_seconds: float = 300.0) -> None:
        super().__init__(topic_arn="arn:aws:sns:mock:pm-alerts", cooldown_seconds=cooldown_seconds)
        self.dispatched_alerts: list[AlertPayload] = []

    def _dispatch(self, payload: AlertPayload) -> None:
        self.dispatched_alerts.append(payload)
