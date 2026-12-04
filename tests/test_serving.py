"""Tests for the serving layer (no MLflow; a stub model stands in)."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.labels.labeling import LEADERSHIP_SENDERS
from src.serving import config
from src.serving.app import app
from src.serving.lookup import (
    UNSEEN_SENDER_FREQUENCY,
    build_header,
    build_sender_lookup,
    load_sender_lookup,
    save_sender_lookup,
    sender_frequency_for,
)
from src.serving.metadata import ServingStartupError
from src.serving.prediction_log import PredictionLog
from src.serving.predictor import CAVEATS, PREDICT_NOTE, Predictor, build_feature_row
from src.training.train import BEHAVIORAL_FEATURES
from tests.serving_helpers import StubModel, make_metadata


@pytest.fixture
def lookup() -> dict[str, int]:
    return {"kenneth.lay@enron.com": 500, "a@b.com": 1}


@pytest.fixture
def client(lookup: dict[str, int]) -> Iterator[TestClient]:
    app.state.predictor = Predictor(StubModel(), make_metadata(), lookup)
    with TestClient(app) as test_client:
        yield test_client
    app.state.predictor = None


def test_build_lookup_normalizes_and_roundtrips(tmp_path) -> None:
    df = pd.DataFrame(
        {
            "from": ['"Lay, Kenneth" <Kenneth.Lay@enron.com>', "x@y.com", None],
            "sender_frequency": [7, 2, 0],
        }
    )
    built = build_sender_lookup(df)
    assert built == {"kenneth.lay@enron.com": 7, "x@y.com": 2}
    path = tmp_path / "l.json"
    save_sender_lookup(built, path, build_header("b" * 64, 3))
    assert load_sender_lookup(path) == built


def test_build_lookup_rejects_inconsistent_frequency() -> None:
    df = pd.DataFrame({"from": ["a@b.com", "A@B.com"], "sender_frequency": [1, 2]})
    with pytest.raises(ValueError):
        build_sender_lookup(df)


def test_sender_frequency_cases(lookup: dict[str, int]) -> None:
    assert sender_frequency_for("kenneth.lay@enron.com", lookup) == (500, True)
    assert sender_frequency_for("abcd@duck.com", lookup) == (
        UNSEEN_SENDER_FREQUENCY,
        False,
    )
    assert sender_frequency_for(None, lookup) == (0, False)
    assert sender_frequency_for("", lookup) == (0, False)


def test_feature_row_columns_and_values(lookup: dict[str, int]) -> None:
    row, seen = build_feature_row(
        "kenneth.lay@enron.com", "RE: ok?", "Mon, 14 May 2001 16:39:00 -0700", lookup
    )
    assert list(row.columns) == list(BEHAVIORAL_FEATURES)
    assert seen
    values = row.iloc[0]
    assert values["sender_frequency"] == 500
    assert values["has_question_mark"] == 1
    assert values["thread_depth"] == 1
    assert values["subject_length"] == len("RE: ok?")


def test_feature_row_bad_date_and_nulls(lookup: dict[str, int]) -> None:
    row, seen = build_feature_row(None, None, "garbage", lookup)
    assert not seen
    assert row.iloc[0]["hour_of_day"] == -1
    assert row.iloc[0]["day_of_week"] == -1
    assert row.iloc[0]["subject_length"] == 0


def test_health_and_model_info(client: TestClient) -> None:
    assert client.get("/health").json() == {
        "status": "ok",
        "model_run_id": "run",
        "model_version": "3",
    }
    info = client.get("/model-info").json()
    assert info["feature_columns"] == list(BEHAVIORAL_FEATURES)
    assert info["threshold"] == 0.99
    assert info["sender_lookup_size"] == 2
    assert "leadership" in info["caveats"]
    assert info["model_name"] == "email-priority"
    assert info["model_version"] == "3"
    assert info["alias"] == "champion"
    assert info["model_uri"] == "models:/email-priority/3"
    assert info["threshold_source_run"] == "eval-run"
    assert info["tags"] == make_metadata().tags


def test_predict_unseen_sender_not_flagged(client: TestClient) -> None:
    body = client.post(
        "/predict", json={"from": "abcd@duck.com", "subject": "hi", "date": None}
    ).json()
    assert body["flagged"] is False
    assert body["sender_seen_in_training"] is False
    assert body["features"]["sender_frequency"] == UNSEEN_SENDER_FREQUENCY
    assert body["note"] == PREDICT_NOTE
    assert "caveats" not in body


def test_predict_leadership_sender_flagged(client: TestClient) -> None:
    leader = next(iter(LEADERSHIP_SENDERS))
    body = client.post("/predict", json={"from": leader, "subject": "x"}).json()
    assert body["flagged"] is True
    assert body["score"] >= body["threshold"]
    assert "probability" not in body


def test_omitted_date_field_gives_sentinel_features(client: TestClient) -> None:
    body = client.post("/predict", json={"from": "a@b.com", "subject": "hi"})
    assert body.status_code == 200
    assert body.json()["features"]["hour_of_day"] == -1
    assert body.json()["features"]["day_of_week"] == -1


@pytest.mark.parametrize("date", [None, "garbage", "", "32 Foo 2001"])
def test_missing_or_unparseable_date_gives_sentinel(
    lookup: dict[str, int], date: str | None
) -> None:
    row, _ = build_feature_row("a@b.com", "hi", date, lookup)
    assert row.iloc[0]["hour_of_day"] == -1
    assert row.iloc[0]["day_of_week"] == -1


@pytest.mark.parametrize("sender", [None, "", "   "])
def test_null_or_empty_sender_gives_zero_frequency(
    lookup: dict[str, int], sender: str | None
) -> None:
    row, seen = build_feature_row(sender, "hi", None, lookup)
    assert row.iloc[0]["sender_frequency"] == 0
    assert not seen


def test_unseen_sender_gives_frequency_one(lookup: dict[str, int]) -> None:
    row, seen = build_feature_row("new.person@example.com", "hi", None, lookup)
    assert row.iloc[0]["sender_frequency"] == UNSEEN_SENDER_FREQUENCY == 1
    assert not seen


def test_caveat_wording(client: TestClient) -> None:
    text = client.get("/model-info").json()["caveats"]
    assert text == CAVEATS
    assert "ADR-013" in text and "ADR-005" in text
    assert "not a genuine urgency predictor" in text
    assert "uncalibrated" in text and "scale_pos_weight" in text
    assert "not a probability" in text
    # The test-split statement is scoped to that split and not a guarantee.
    assert "On the held-out test split" in text
    assert "60 of 60" in text and "non-leadership F1 0" in text
    assert "not a guarantee" in text
    assert "can score below the threshold" in text
    # The old unscoped claim and internal run text are gone.
    assert "flag equals" not in text
    assert "with-keyword-features" not in text and "behavioral-only" not in text


def test_predict_returns_only_a_one_line_note(client: TestClient) -> None:
    body = client.post("/predict", json={"subject": "x"}).json()
    assert (
        body["note"] == PREDICT_NOTE == "Reference model; see /model-info for caveats."
    )
    assert "\n" not in body["note"]
    assert CAVEATS not in str(body)


def test_leadership_sender_can_score_below_threshold(
    lookup: dict[str, int],
) -> None:
    """The stated limitation is real: nothing forces a leadership flag."""

    class LowModel:
        def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
            return np.array([[0.4554, 0.5446]])

    predictor = Predictor(LowModel(), make_metadata(tuned_threshold="0.9943"), lookup)
    score, flagged, _, features = predictor.predict(
        "kenneth.lay@enron.com", "RE: budget?", None
    )
    assert features["sender_is_leadership"] == 1.0
    assert score < predictor.threshold and flagged is False


def test_503_when_model_missing() -> None:
    app.state.predictor = None
    # No context manager: lifespan (and any real model load) is not run.
    plain = TestClient(app)
    assert plain.get("/health").status_code == 503


# ---- /metrics and prediction logging (monitoring M1)

BODY = {"from": "a@b.com", "subject": "hi?", "date": "2001-09-14 14:05:43-07:00"}


def _metric(client: TestClient, name: str) -> float | None:
    """Value of the first sample whose line starts with `name ` (exact series)."""
    for line in client.get("/metrics").text.splitlines():
        if line.startswith(f"{name} "):
            return float(line.split()[-1])
    return None


@pytest.fixture
def logged_client(
    lookup: dict[str, int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    """A client whose app writes a real prediction log in tmp_path."""
    monkeypatch.setattr(config, "PREDICTION_LOG_DB", tmp_path / "p.db")
    app.state.predictor = Predictor(StubModel(), make_metadata(), lookup)
    with TestClient(app) as test_client:
        yield test_client
    app.state.predictor = None


def test_metrics_endpoint_content_type_and_updates_after_predict(
    client: TestClient,
) -> None:
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain; version=")
    assert _metric(client, "predictions_total") == 0.0
    assert client.post("/predict", json=BODY).status_code == 200
    assert _metric(client, "predictions_total") == 1.0
    assert 'api_requests_total{handler="/predict",status="200"} 1.0' in (
        client.get("/metrics").text
    )
    assert _metric(client, "prediction_log_enabled") == 0.0
    assert _metric(client, "model_threshold") == 0.99
    assert 'model_info{bundle_sha256="none",model_version="3"} 1.0' in (
        client.get("/metrics").text
    )


def test_metrics_requests_are_not_counted_and_no_redirect(client: TestClient) -> None:
    response = client.get("/metrics", follow_redirects=False)
    assert response.status_code == 200
    assert 'handler="/metrics"' not in client.get("/metrics").text


def test_validation_error_is_counted_as_422(client: TestClient) -> None:
    response = client.post("/predict", content="not json")
    assert response.status_code == 422
    assert 'api_requests_total{handler="/predict",status="422"} 1.0' in (
        client.get("/metrics").text
    )
    assert _metric(client, "predictions_total") == 0.0


def test_unknown_paths_share_one_unmatched_label(client: TestClient) -> None:
    for i in range(20):
        assert client.get(f"/no/such/{i}").status_code == 404
    text = client.get("/metrics").text
    assert 'api_requests_total{handler="unmatched",status="404"} 20.0' in text
    assert "/no/such" not in text


def test_predict_writes_one_row_per_request(logged_client: TestClient) -> None:
    for _ in range(3):
        assert logged_client.post("/predict", json=BODY).status_code == 200
    assert _metric(logged_client, "prediction_log_written_total") == 3.0
    assert _metric(logged_client, "prediction_log_enabled") == 1.0
    path = config.PREDICTION_LOG_DB
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT model_version, sender_seen_in_training, latency_ms "
            "FROM predictions"
        ).fetchall()
    finally:
        con.close()
    assert len(rows) == 3
    assert all(r[0] == "3" and r[1] == 1 and r[2] > 0 for r in rows)


def test_sentinel_sender_and_subject_reach_neither_metrics_nor_database(
    logged_client: TestClient,
) -> None:
    sender, subject = "sentinel.person@example.com", "sentinel-subject-xyz"
    response = logged_client.post(
        "/predict", json={"from": sender, "subject": subject, "date": None}
    )
    assert response.status_code == 200
    assert _metric(logged_client, "prediction_log_written_total") == 1.0
    assert sender not in logged_client.get("/metrics").text
    assert subject not in logged_client.get("/metrics").text
    base = config.PREDICTION_LOG_DB
    # The connection is still open, so the -wal file holds the row: scan all files.
    files = [base, *base.parent.glob("p.db-*")]
    assert any(f.name.endswith("-wal") for f in files)
    for token in (sender, "sentinel.person", subject):
        assert all(token.encode() not in f.read_bytes() for f in files)


def test_a_raising_record_still_returns_200_and_counts_a_write_failure(
    logged_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(self: PredictionLog, record: object) -> bool:
        raise RuntimeError("log exploded")

    monkeypatch.setattr(PredictionLog, "record", boom)
    response = logged_client.post("/predict", json=BODY)
    assert response.status_code == 200
    assert response.json()["sender_seen_in_training"] is True
    assert (
        _metric(logged_client, 'prediction_log_failures_total{reason="write"}') == 1.0
    )
    assert _metric(logged_client, "predictions_total") == 1.0


def test_an_unusable_log_path_does_not_abort_startup_or_fail_predict(
    lookup: dict[str, int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setattr(config, "PREDICTION_LOG_DB", blocker / "p.db")
    app.state.predictor = Predictor(StubModel(), make_metadata(), lookup)
    try:
        with TestClient(app) as test_client:
            assert test_client.get("/health").status_code == 200
            assert test_client.post("/predict", json=BODY).status_code == 200
            assert (
                _metric(test_client, 'prediction_log_failures_total{reason="open"}')
                == 1.0
            )
            assert _metric(test_client, "prediction_log_written_total") == 0.0
            assert _metric(test_client, "prediction_log_enabled") == 1.0
    finally:
        app.state.predictor = None


def test_model_failure_still_aborts_startup_even_with_logging_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "PREDICTION_LOG_DB", tmp_path / "p.db")
    monkeypatch.setattr(config, "MODEL_SOURCE", None)
    app.state.predictor = None
    with pytest.raises(ServingStartupError, match="MODEL_SOURCE must be one of"):
        with TestClient(app):
            pass
    assert not (tmp_path / "p.db").exists()  # logging was never opened


def test_shutdown_closes_the_log_connection(
    lookup: dict[str, int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "PREDICTION_LOG_DB", tmp_path / "p.db")
    app.state.predictor = Predictor(StubModel(), make_metadata(), lookup)
    try:
        with TestClient(app):
            log = app.state.prediction_log
            assert log._conn is not None
        assert log._conn is None
    finally:
        app.state.predictor = None


def test_a_fresh_app_already_lists_the_route_series_at_zero(client: TestClient) -> None:
    text = client.get("/metrics").text
    for handler in ("/health", "/model-info", "/predict", "unmatched"):
        assert f'api_request_duration_seconds_count{{handler="{handler}"}} 0.0' in text
        for status in (200, 404, 422, 500):
            series = f'api_requests_total{{handler="{handler}",status="{status}"}} 0.0'
            assert series in text, series
    # Documentation routes and /metrics itself are not handlers.
    assert 'handler="/metrics"' not in text
    assert 'handler="/openapi.json"' not in text and 'handler="/docs"' not in text


def test_first_burst_is_counted_on_top_of_the_zero_series(client: TestClient) -> None:
    for _ in range(5):
        assert client.post("/predict", json=BODY).status_code == 200
    text = client.get("/metrics").text
    assert 'api_requests_total{handler="/predict",status="200"} 5.0' in text
    assert 'api_request_duration_seconds_count{handler="/predict"} 5.0' in text
