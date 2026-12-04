"""Synchronous SQLite prediction log (monitoring M1, ADR-018).

One connection per process, guarded by a lock, WAL mode. The log never stores a
sender, a subject or a hash of either. Logging must never break a request:
`open` and `record` swallow every error and report it through `on_failure`.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from src.features.columns import BEHAVIORAL_FEATURES

logger = logging.getLogger(__name__)

SCHEMA_VERSION: int = 1
#: Minimum seconds between attempts to open the database after a failure.
REOPEN_INTERVAL_S: float = 30.0
BUSY_TIMEOUT_MS: int = 50

COLUMNS: tuple[str, ...] = (
    "id",
    "ts_utc",
    "model_version",
    *BEHAVIORAL_FEATURES,
    "score",
    "flagged",
    "sender_seen_in_training",
    "latency_ms",
)
_FEATURE_DDL = ",\n    ".join(f"{name} INTEGER" for name in BEHAVIORAL_FEATURES)
_CREATE_SQL = f"""CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT,
    model_version TEXT NOT NULL,
    {_FEATURE_DDL},
    score REAL NOT NULL,
    flagged INTEGER NOT NULL,
    sender_seen_in_training INTEGER NOT NULL,
    latency_ms REAL NOT NULL
)"""
_INDEX_SQL = "CREATE INDEX IF NOT EXISTS idx_predictions_ts ON predictions (ts_utc)"
_INSERT_COLUMNS = COLUMNS[1:]
_INSERT_SQL = (
    f"INSERT INTO predictions ({', '.join(_INSERT_COLUMNS)}) "
    f"VALUES ({', '.join('?' * len(_INSERT_COLUMNS))})"
)


@dataclass(frozen=True)
class PredictionRecord:
    """One prediction as stored: features and outcome only, no sender or subject."""

    ts_utc: str
    model_version: str
    features: dict[str, float]
    score: float
    flagged: bool
    sender_seen_in_training: bool
    latency_ms: float

    def as_row(self) -> tuple[object, ...]:
        """Values in the order of `_INSERT_COLUMNS`."""
        return (
            self.ts_utc,
            self.model_version,
            *(int(self.features[name]) for name in BEHAVIORAL_FEATURES),
            self.score,
            int(self.flagged),
            int(self.sender_seen_in_training),
            self.latency_ms,
        )


class PredictionLog:
    """Append-only prediction log; disabled when `path` is None."""

    def __init__(
        self,
        path: Path | None,
        on_failure: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.path = path
        self._on_failure = on_failure or (lambda reason: None)
        self._clock = clock
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._last_open_attempt: float | None = None

    @property
    def enabled(self) -> bool:
        """True when a path is configured (the database may still be unopened)."""
        return self.path is not None

    def open(self) -> bool:
        """Open the database now; returns True on success, never raises."""
        with self._lock:
            return self._open_locked()

    def record(self, record: PredictionRecord) -> bool:
        """Insert one row; returns True if written. Never raises."""
        if self.path is None:
            return False
        with self._lock:
            if self._conn is None and not self._due_for_open():
                return False
            if self._conn is None and not self._open_locked():
                return False
            try:
                self._insert(record)
            except Exception:  # noqa: BLE001 - logging must not fail a request
                logger.exception("prediction log insert failed")
                self._on_failure("write")
                return False
            return True

    def close(self) -> None:
        """Close the connection; safe to call more than once."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def _due_for_open(self) -> bool:
        last = self._last_open_attempt
        return last is None or self._clock() - last >= REOPEN_INTERVAL_S

    def _insert(self, record: PredictionRecord) -> None:
        assert self._conn is not None
        self._conn.execute(_INSERT_SQL, record.as_row())

    def _open_locked(self) -> bool:
        if self.path is None:
            return False
        if self._conn is not None:
            return True
        self._last_open_attempt = self._clock()
        try:
            conn = sqlite3.connect(
                self.path, check_same_thread=False, isolation_level=None
            )
            try:
                conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                self._ensure_schema(conn)
            except Exception:
                conn.close()
                raise
        except Exception:  # noqa: BLE001 - any open problem is only counted
            logger.exception("cannot open prediction log %s", self.path)
            self._on_failure("open")
            return False
        self._conn = conn
        return True

    @staticmethod
    def _ensure_schema(conn: sqlite3.Connection) -> None:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, SCHEMA_VERSION):
            raise RuntimeError(f"prediction log schema version {version} unsupported")
        conn.execute(_CREATE_SQL)
        conn.execute(_INDEX_SQL)
        conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
