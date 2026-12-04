"""Tests for src/serving/metrics.py (private registries, Prometheus text format)."""

from __future__ import annotations

import pytest
from prometheus_client.parser import text_string_to_metric_families

from src.serving import metrics as m
from src.serving.metrics import Metrics
from tests.serving_helpers import make_metadata


def parse(metrics: Metrics) -> dict[str, list]:
    """Parse the exposition text into {sample name: [samples]}."""
    out: dict[str, list] = {}
    for family in text_string_to_metric_families(metrics.render().decode()):
        for sample in family.samples:
            out.setdefault(sample.name, []).append(sample)
    return out


def value(metrics: Metrics, name: str, **labels: str) -> float | None:
    for sample in parse(metrics).get(name, []):
        if sample.labels == labels:
            return sample.value
    return None


@pytest.fixture
def metrics() -> Metrics:
    return Metrics(make_metadata(), log_enabled=True)


def test_registries_are_isolated_so_repeated_construction_is_safe() -> None:
    first = Metrics(make_metadata(), log_enabled=True)
    second = Metrics(make_metadata(), log_enabled=False)
    first.observe_prediction(0.5, True, False)
    assert value(first, "predictions_total") == 1.0
    assert value(second, "predictions_total") == 0.0
    assert value(first, "prediction_log_enabled") == 1.0
    assert value(second, "prediction_log_enabled") == 0.0


def test_output_parses_with_the_prometheus_text_parser(metrics: Metrics) -> None:
    metrics.observe_request("/predict", 200, 0.004)
    families = {
        f.name for f in text_string_to_metric_families(metrics.render().decode())
    }
    assert {
        "api_requests",
        "api_request_duration_seconds",
        "prediction_score",
        "predictions",
        "predictions_flagged",
        "predictions_unseen_sender",
        "prediction_log_failures",
        "prediction_log_written",
        "prediction_log_enabled",
        "model_threshold",
        "model_info",
    } <= families


def test_request_labels_are_handler_and_status(metrics: Metrics) -> None:
    metrics.observe_request("/predict", 200, 0.01)
    metrics.observe_request("/predict", 422, 0.01)
    assert value(metrics, "api_requests_total", handler="/predict", status="200") == 1
    assert value(metrics, "api_requests_total", handler="/predict", status="422") == 1
    assert value(metrics, "api_request_duration_seconds_count", handler="/predict") == 2


def test_many_unmatched_paths_collapse_to_one_label_set(metrics: Metrics) -> None:
    for i in range(100):
        metrics.observe_request(m.UNMATCHED_HANDLER, 404, 0.001)
    samples = [s for s in parse(metrics)["api_requests_total"] if s.value]
    assert len(samples) == 1
    assert samples[0].labels == {"handler": "unmatched", "status": "404"}
    assert samples[0].value == 100


def test_latency_histogram_buckets(metrics: Metrics) -> None:
    metrics.observe_request("/health", 200, 0.002)
    les = [
        s.labels["le"]
        for s in parse(metrics)["api_request_duration_seconds_bucket"]
        if s.labels["handler"] == "/health"
    ]
    assert les == [
        "0.001",
        "0.0025",
        "0.005",
        "0.01",
        "0.025",
        "0.05",
        "0.1",
        "0.25",
        "0.5",
        "1.0",
        "2.5",
        "+Inf",
    ]


def test_score_histogram_buckets_and_observation(metrics: Metrics) -> None:
    metrics.observe_prediction(0.9945, True, True)
    samples = parse(metrics)["prediction_score_bucket"]
    assert [s.labels["le"] for s in samples] == [
        "0.01",
        "0.05",
        "0.1",
        "0.25",
        "0.5",
        "0.75",
        "0.9",
        "0.95",
        "0.98",
        "0.99",
        "0.994",
        "0.996",
        "0.998",
        "1.0",
        "+Inf",
    ]
    by_le = {s.labels["le"]: s.value for s in samples}
    assert by_le["0.994"] == 0 and by_le["0.996"] == 1  # 0.9945 lands in (0.994, 0.996]


def test_prediction_counters(metrics: Metrics) -> None:
    metrics.observe_prediction(0.1, False, True)
    metrics.observe_prediction(0.999, True, False)
    assert value(metrics, "predictions_total") == 2
    assert value(metrics, "predictions_flagged_total") == 1
    assert value(metrics, "predictions_unseen_sender_total") == 1


def test_log_failure_reasons_start_at_zero_and_count(metrics: Metrics) -> None:
    assert value(metrics, "prediction_log_failures_total", reason="open") == 0
    assert value(metrics, "prediction_log_failures_total", reason="write") == 0
    metrics.log_failure("open")
    assert value(metrics, "prediction_log_failures_total", reason="open") == 1
    assert value(metrics, "prediction_log_failures_total", reason="write") == 0
    assert value(metrics, "prediction_log_written_total") == 0


def test_threshold_and_model_info(metrics: Metrics) -> None:
    assert value(metrics, "model_threshold") == 0.99
    assert value(metrics, "model_info", model_version="3", bundle_sha256="none") == 1.0


def test_model_info_carries_the_bundle_sha256() -> None:
    meta = make_metadata()
    object.__setattr__(meta, "bundle_sha256", "ab" * 32)
    labelled = Metrics(meta, log_enabled=False)
    assert (
        value(labelled, "model_info", model_version="3", bundle_sha256="ab" * 32) == 1
    )


def test_known_handlers_and_statuses_exist_at_zero_from_the_start() -> None:
    fresh = Metrics(make_metadata(), log_enabled=True, handlers=["/predict", "/health"])
    for handler in ("/predict", "/health", m.UNMATCHED_HANDLER):
        assert value(fresh, "api_request_duration_seconds_count", handler=handler) == 0
        assert (
            value(
                fresh, "api_request_duration_seconds_bucket", handler=handler, le="+Inf"
            )
            == 0
        )
        for status in m.PRECREATED_STATUSES:
            labels = {"handler": handler, "status": str(status)}
            assert value(fresh, "api_requests_total", **labels) == 0, labels
    assert value(fresh, "api_requests_total", handler="/metrics", status="200") is None
    assert m.PRECREATED_STATUSES == (200, 404, 422, 500)


def test_precreated_series_stay_bounded_and_count_from_zero() -> None:
    fresh = Metrics(make_metadata(), log_enabled=True, handlers=["/predict"])
    assert len(parse(fresh)["api_requests_total"]) == 2 * len(m.PRECREATED_STATUSES)
    fresh.observe_request("/predict", 200, 0.01)
    assert value(fresh, "api_requests_total", handler="/predict", status="200") == 1
    assert value(fresh, "api_request_duration_seconds_count", handler="/predict") == 1
