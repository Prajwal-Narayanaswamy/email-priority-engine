"""Prometheus metrics for the API (monitoring M1, ADR-018).

A fresh registry per `Metrics` instance, so tests and repeated lifespans never
hit duplicate-registration errors. Labels are bounded: route templates and
status codes only, never raw paths, senders or subjects.
"""

from __future__ import annotations

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from src.serving.metadata import ServingMetadata

UNMATCHED_HANDLER: str = "unmatched"
LATENCY_BUCKETS: tuple[float, ...] = (
    0.001,
    0.0025,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1,
    2.5,
)
#: Resolution near the 0.9943 threshold; revisit if the threshold moves.
SCORE_BUCKETS: tuple[float, ...] = (
    0.01,
    0.05,
    0.1,
    0.25,
    0.5,
    0.75,
    0.9,
    0.95,
    0.98,
    0.99,
    0.994,
    0.996,
    0.998,
    1.0,
)
FAILURE_REASONS: tuple[str, ...] = ("open", "write")


class Metrics:
    """All API metrics on one private registry."""

    def __init__(self, metadata: ServingMetadata, log_enabled: bool) -> None:
        self.registry = CollectorRegistry()
        reg = self.registry
        self.requests = Counter(
            "api_requests_total", "HTTP requests", ["handler", "status"], registry=reg
        )
        self.duration = Histogram(
            "api_request_duration_seconds",
            "HTTP request duration",
            ["handler"],
            buckets=LATENCY_BUCKETS,
            registry=reg,
        )
        self.score = Histogram(
            "prediction_score",
            "Model score of each prediction (uncalibrated)",
            buckets=SCORE_BUCKETS,
            registry=reg,
        )
        self.predictions = Counter("predictions", "Predictions served", registry=reg)
        self.flagged = Counter(
            "predictions_flagged", "Predictions at or above the threshold", registry=reg
        )
        self.unseen_sender = Counter(
            "predictions_unseen_sender",
            "Predictions whose sender was not in the training lookup",
            registry=reg,
        )
        self.log_failures = Counter(
            "prediction_log_failures",
            "Prediction log failures",
            ["reason"],
            registry=reg,
        )
        self.log_written = Counter(
            "prediction_log_written", "Rows written to the prediction log", registry=reg
        )
        self.log_enabled = Gauge(
            "prediction_log_enabled", "1 if a log path is configured", registry=reg
        )
        self.threshold = Gauge(
            "model_threshold", "Validation-tuned flag threshold", registry=reg
        )
        info = Gauge(
            "model_info",
            "Served model identity (always 1)",
            ["model_version", "bundle_sha256"],
            registry=reg,
        )
        for reason in FAILURE_REASONS:
            self.log_failures.labels(reason)  # export 0 so rate() has a series
        self.log_enabled.set(1 if log_enabled else 0)
        self.threshold.set(metadata.threshold)
        info.labels(metadata.version, metadata.bundle_sha256 or "none").set(1)

    def observe_request(self, handler: str, status: int, seconds: float) -> None:
        """Count one HTTP request and its duration."""
        self.requests.labels(handler, str(status)).inc()
        self.duration.labels(handler).observe(seconds)

    def observe_prediction(self, score: float, flagged: bool, seen: bool) -> None:
        """Update the prediction counters and the score histogram."""
        self.predictions.inc()
        self.score.observe(score)
        if flagged:
            self.flagged.inc()
        if not seen:
            self.unseen_sender.inc()

    def log_failure(self, reason: str) -> None:
        """Count a prediction-log failure (`open` or `write`)."""
        self.log_failures.labels(reason).inc()

    def render(self) -> bytes:
        """Prometheus text exposition of this registry."""
        return generate_latest(self.registry)
