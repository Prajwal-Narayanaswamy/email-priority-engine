"""Tests for src/serving/prediction_log.py (real SQLite in tmp_path)."""

from __future__ import annotations

import logging
import sqlite3
import statistics
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from src.features.columns import BEHAVIORAL_FEATURES
from src.serving import prediction_log as pl
from src.serving.prediction_log import PredictionLog, PredictionRecord


def make_record(**overrides: object) -> PredictionRecord:
    fields: dict[str, object] = {
        "ts_utc": "2026-12-03T10:00:00.000+00:00",
        "model_version": "3",
        "features": {name: float(i) for i, name in enumerate(BEHAVIORAL_FEATURES)},
        "score": 0.25,
        "flagged": False,
        "sender_seen_in_training": True,
        "latency_ms": 1.5,
    }
    fields.update(overrides)
    return PredictionRecord(**fields)  # type: ignore[arg-type]


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def failures() -> list[str]:
    return []


@pytest.fixture
def log(tmp_path: Path, failures: list[str]) -> Iterator[PredictionLog]:
    created = PredictionLog(tmp_path / "p.db", on_failure=failures.append)
    assert created.open()
    yield created
    created.close()


def _read(path: Path, sql: str) -> list[tuple]:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def test_schema_has_exactly_the_planned_columns_and_no_sender_or_subject(
    log: PredictionLog,
) -> None:
    rows = _read(log.path, "PRAGMA table_info(predictions)")
    columns = [r[1] for r in rows]
    assert columns == [
        "id",
        "ts_utc",
        "model_version",
        *BEHAVIORAL_FEATURES,
        "score",
        "flagged",
        "sender_seen_in_training",
        "latency_ms",
    ]
    assert columns == list(pl.COLUMNS)
    banned = {"from", "sender", "sender_hash", "subject", "subject_hash", "email"}
    assert not banned & set(columns)
    assert [r[2] for r in rows if r[1] in BEHAVIORAL_FEATURES] == ["INTEGER"] * len(
        BEHAVIORAL_FEATURES
    )
    assert _read(log.path, "PRAGMA user_version") == [(1,)]
    index_sql = _read(log.path, "SELECT sql FROM sqlite_master WHERE type='index'")
    assert any("ts_utc" in (r[0] or "") for r in index_sql)


def test_wal_mode_is_on(log: PredictionLog) -> None:
    assert _read(log.path, "PRAGMA journal_mode") == [("wal",)]


def test_row_round_trips(log: PredictionLog) -> None:
    assert log.record(make_record(flagged=True, sender_seen_in_training=False))
    (row,) = _read(log.path, "SELECT * FROM predictions")
    names = list(pl.COLUMNS)
    values = dict(zip(names, row, strict=True))
    assert values["id"] == 1
    assert values["model_version"] == "3"
    assert values["sender_frequency"] == 0
    assert values["thread_depth"] == len(BEHAVIORAL_FEATURES) - 1
    assert values["score"] == 0.25
    assert values["flagged"] == 1
    assert values["sender_seen_in_training"] == 0
    assert values["latency_ms"] == 1.5


def test_disabled_when_path_is_none(failures: list[str]) -> None:
    disabled = PredictionLog(None, on_failure=failures.append)
    assert not disabled.enabled
    assert disabled.open() is False
    assert disabled.record(make_record()) is False
    disabled.close()
    assert failures == []


def test_unopenable_path_does_not_raise_and_counts_open(
    tmp_path: Path, failures: list[str]
) -> None:
    parent_is_a_file = tmp_path / "file"
    parent_is_a_file.write_text("x")
    broken = PredictionLog(parent_is_a_file / "p.db", on_failure=failures.append)
    assert broken.open() is False
    assert broken.record(make_record()) is False
    assert failures == ["open"]


def test_reopen_is_rate_limited_and_recovers(
    tmp_path: Path, failures: list[str]
) -> None:
    clock = FakeClock()
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    path = blocker / "p.db"
    log = PredictionLog(path, on_failure=failures.append, clock=clock)
    assert log.open() is False  # attempt 1 at t=1000
    for _ in range(5):  # within 30 s: no further attempts, nothing counted
        clock.now += 5
        assert log.record(make_record()) is False
    assert failures == ["open"]

    blocker.unlink()  # the path becomes valid
    blocker.mkdir()
    clock.now += 4.9  # still inside the window (29.9 s since the attempt)
    assert log.record(make_record()) is False
    assert failures == ["open"]

    clock.now += 0.2  # 30.1 s: one new attempt, which now succeeds
    assert log.record(make_record()) is True
    assert failures == ["open"]
    assert _read(path, "SELECT COUNT(*) FROM predictions") == [(1,)]
    log.close()


def test_failed_reopen_counts_open_again_after_the_interval(
    tmp_path: Path, failures: list[str]
) -> None:
    clock = FakeClock()
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    log = PredictionLog(blocker / "p.db", on_failure=failures.append, clock=clock)
    log.open()
    clock.now += pl.REOPEN_INTERVAL_S
    log.record(make_record())
    assert failures == ["open", "open"]


def test_insert_error_counts_write_and_later_inserts_work(
    log: PredictionLog, failures: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    real_insert = log._insert
    calls = {"n": 0}

    def flaky(record: PredictionRecord) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise sqlite3.OperationalError("disk I/O error")
        real_insert(record)

    monkeypatch.setattr(log, "_insert", flaky)
    assert log.record(make_record()) is False
    assert failures == ["write"]
    assert log.record(make_record()) is True
    assert _read(log.path, "SELECT COUNT(*) FROM predictions") == [(1,)]


def test_reader_can_read_while_writes_continue(log: PredictionLog) -> None:
    log.record(make_record())
    reader = sqlite3.connect(f"file:{log.path}?mode=ro", uri=True)
    try:
        assert reader.execute("SELECT COUNT(*) FROM predictions").fetchone() == (1,)
        assert log.record(make_record())
        assert reader.execute("SELECT COUNT(*) FROM predictions").fetchone() == (2,)
    finally:
        reader.close()


def test_close_is_idempotent(tmp_path: Path) -> None:
    log = PredictionLog(tmp_path / "p.db")
    assert log.open()
    log.close()
    log.close()
    assert log._conn is None


def test_existing_database_with_an_unknown_schema_version_is_not_used(
    tmp_path: Path, failures: list[str]
) -> None:
    path = tmp_path / "p.db"
    con = sqlite3.connect(path)
    con.execute("PRAGMA user_version=7")
    con.close()
    log = PredictionLog(path, on_failure=failures.append)
    assert log.open() is False
    assert failures == ["open"]


def test_reopening_an_existing_database_keeps_its_rows(tmp_path: Path) -> None:
    path = tmp_path / "p.db"
    first = PredictionLog(path)
    first.open()
    first.record(make_record())
    first.close()
    second = PredictionLog(path)
    assert second.open()
    assert second.record(make_record())
    second.close()
    assert _read(path, "SELECT COUNT(*) FROM predictions") == [(2,)]


def test_failures_are_logged_with_the_logging_module(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    with caplog.at_level(logging.ERROR, logger=pl.logger.name):
        PredictionLog(blocker / "p.db").open()
    assert "cannot open prediction log" in caplog.text


def test_the_record_type_has_no_sender_or_subject_field() -> None:
    # The byte-level sentinel scan through the real app is in test_serving.py.
    fields = set(PredictionRecord.__dataclass_fields__)
    assert not {"sender", "from_", "subject", "email"} & fields


def test_insert_latency_p99_is_reported_and_below_5_ms(
    log: PredictionLog, capsys: pytest.CaptureFixture[str]
) -> None:
    record = make_record()
    timings: list[float] = []
    for _ in range(1000):
        start = time.perf_counter()
        assert log.record(record)
        timings.append((time.perf_counter() - start) * 1000)
    cuts = statistics.quantiles(timings, n=100)
    p50, p99 = cuts[49], cuts[98]
    with capsys.disabled():
        print(
            f"\n[insert latency, 1000 inserts] p50={p50:.3f} ms "
            f"p99={p99:.3f} ms max={max(timings):.3f} ms"
        )
    assert p99 <= 5.0, f"insert p99 {p99:.3f} ms is above 5 ms: stop and report"
