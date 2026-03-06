"""
Alert manager for emotion-based escalation.

Triggers alerts when anger or disgust is detected above a confidence threshold.
Alerts are appended to a JSON-lines log file for easy streaming / ingestion.

Alert levels:
    WARNING  — confidence in [0.80, 0.90)
    CRITICAL — confidence >= 0.90
"""

import json
import logging
import os
from datetime import datetime, timezone

# Emotions that warrant an alert when detected with high confidence
ALERT_EMOTIONS = {"anger", "disgust"}

# Confidence thresholds
WARNING_THRESHOLD = 0.80
CRITICAL_THRESHOLD = 0.90

# Path to the JSON-lines alert log (one JSON object per line)
LOG_PATH = os.path.join(os.path.dirname(__file__), "alert_log.json")

logger = logging.getLogger(__name__)


def _determine_level(confidence: float) -> str:
    """
    Map a confidence score to an alert level string.

    Args:
        confidence: Confidence score from the emotion model [0, 1].

    Returns:
        "CRITICAL" if confidence >= 0.90, else "WARNING".
    """
    return "CRITICAL" if confidence >= CRITICAL_THRESHOLD else "WARNING"


class AlertManager:
    """Evaluates emotion results and writes alerts to a persistent log file."""

    def __init__(self, log_path: str = LOG_PATH):
        self.log_path = log_path
        # Ensure the directory containing the log file exists
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

    def evaluate(self, text: str, emotion_result: dict) -> dict | None:
        """
        Check whether the emotion result should trigger an alert.

        An alert fires when:
            - The top detected emotion is anger or disgust, AND
            - The confidence score exceeds WARNING_THRESHOLD (0.80).

        Args:
            text:           The original input text that was analysed.
            emotion_result: The dict returned by EmotionAnalyzer.analyze().

        Returns:
            The alert dict that was logged, or None if no alert was triggered.
        """
        emotion = emotion_result["emotion"]
        confidence = emotion_result["score"]

        # Only alert for the specific high-risk emotions above the threshold
        if emotion not in ALERT_EMOTIONS or confidence < WARNING_THRESHOLD:
            return None

        alert = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "text": text,
            "emotion": emotion,
            "confidence": confidence,
            "alert_level": _determine_level(confidence),
        }

        self._write_alert(alert)
        # Also surface the alert in the application log so it appears in stdout
        logger.warning(
            "ALERT [%s] emotion=%s confidence=%.4f | %r",
            alert["alert_level"],
            emotion,
            confidence,
            text[:120],  # truncate very long texts in the log line
        )
        return alert

    def _write_alert(self, alert: dict) -> None:
        """
        Append a single alert as a JSON line to the log file.

        Using JSON-lines format (one object per line) makes the log easy to
        tail, grep, and stream into log aggregators without loading the whole
        file into memory.
        """
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(alert, ensure_ascii=False) + "\n")
