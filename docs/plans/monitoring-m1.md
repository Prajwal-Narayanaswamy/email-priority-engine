# Monitoring stage, step M1: prediction logging and /metrics

Status: APPROVED (2026-12-03). Source of truth for M1. Read this file in full before any M1 work.
Rules: AGENTS.md applies; where ponytail guidance conflicts with AGENTS.md, AGENTS.md wins.
Branch: `feature/monitoring-m1`, created from an up-to-date `main`.

## Scope

- M1 (this plan): prediction logging to SQLite, and a Prometheus `/metrics` endpoint in the API.
- M2 (outline below): Prometheus and one Grafana dashboard as a compose profile `monitoring`.
- M3 (outline below): traffic simulator and drift service.
- Out of scope: OpenTelemetry, traces, Alertmanager, automated retraining, the late-2001 replay experiment.

## Approved decisions

1. Write path: synchronous insert in `/predict`, not a queue or writer thread (details below).
2. `prometheus-client` moves into core dependencies and the `serving` extra; the `monitoring` extra is removed. Update README.md (line ~78) and the ADR-017 text in ARCHITECTURE.md that mentions the `monitoring` extra.
3. Residual privacy risk accepted: the 7 features include `sender_frequency` and `sender_is_leadership`, so someone holding the 20k-row sender lookup could sometimes match a near-unique frequency to a sender. Recorded in ADR-018 as a known limitation. The prediction log is handled like the bundle: private, gitignored, never in an image or in CI artifacts.
4. A CI step that starts a container with an unwritable log path is approved. Keep the existing CI job names (branch protection depends on them).
5. SESSION_LOG.md: record PR #6 merged, the branch-protection fix (stale check names, approvals off) and green CI as "reported by the user".

## Findings that shape M1

- ADR-006 already approves SQLite for prediction logging. ADR-015 and ADR-016 list `/metrics`, prediction logging and the monitoring stack as out of scope for their stages; ADR-018 must state that it lifts those items.
- `.env.example` already defines `PREDICTION_LOG_DB=data/predictions.db`. Reuse that variable name.
- `prometheus/prometheus.yml` targets `api:8001`, but the API listens on 8000. Fix in M2.
- `src/serving/config.py` calls `load_dotenv()` at import, so a developer's `.env` could point tests at a real database. An autouse fixture in `tests/conftest.py` forces `config.PREDICTION_LOG_DB = None` unless a test sets it.
- `sender_seen_in_training` must be logged: unseen senders get `sender_frequency` 1, which collides with the rarest trained senders.
- Nothing downstream needs the sender address or subject. Do not log them, or any hash of them.

## 1. Prediction log schema

Table `predictions`, with `PRAGMA user_version = 1`:

| Column | Type |
|---|---|
| id | INTEGER PRIMARY KEY AUTOINCREMENT |
| ts_utc | TEXT, request time, ISO-8601 with milliseconds |
| model_version | TEXT NOT NULL |
| the 7 BEHAVIORAL_FEATURES | INTEGER each, generated from the constant in `src/features/columns.py`, not retyped |
| score | REAL NOT NULL |
| flagged | INTEGER NOT NULL |
| sender_seen_in_training | INTEGER NOT NULL |
| latency_ms | REAL NOT NULL, time around `predictor.predict` only |

- One index on `ts_utc`.
- No sender, hash or subject column. A test asserts the exact column list and scans the database file bytes for a sentinel address.
- Rows are about 100-150 bytes. No pruning in M1; recorded as a known limitation.

## 2. Write path (synchronous)

- One SQLite connection per process, opened with `check_same_thread=False` and guarded by a `threading.Lock`.
- Settings: `journal_mode=WAL`, `synchronous=NORMAL`, `busy_timeout=50` (ms).
- In `/predict`: a single INSERT inside `try/except`. Any exception is counted and the request still returns 200 with its prediction.
- Failure reasons for `prediction_log_failures_total{reason}`:
  - `open`: the path is missing or unwritable. Retry opening at most every 30 seconds, never on every request.
  - `write`: any insert error (disk full, locked, unexpected exception).
- `PREDICTION_LOG_DB` unset means logging is off; the gauge `prediction_log_enabled` shows 0.
- Startup order: the model load stays first in the lifespan and still aborts startup on failure. Logging is opened afterwards and can never abort startup (deliberately the opposite policy).
- Shutdown: the lifespan closes the connection; `close()` is idempotent.
- Latency check: a test measures the insert latency. If p99 is above 5 ms, stop and report before changing the design.

## 3. Container

- The root filesystem stays read-only. WAL needs `-wal` and `-shm` files beside the database, so the log lives in a writable directory.
- `docker/api/Dockerfile`: `RUN mkdir /predictions && chown 10001:10001 /predictions` (after the user is created).
- `docker-compose.yml`: a Docker named volume `prediction_log` mounted read-write at `/predictions`, with `PREDICTION_LOG_DB=/predictions/predictions.db`. Use a named volume, not a WSL bind mount: WAL is unreliable on 9p/drvfs.
- Single worker: the Dockerfile CMD has no `--workers`. In-process metrics and the single connection depend on that, and a test asserts it.

## 4. /metrics

A plain route (not a mount, to avoid the 307 redirect). A fresh `CollectorRegistry` per lifespan, so tests never hit duplicate-registration errors.

| Metric | Type | Labels | Notes |
|---|---|---|---|
| api_requests_total | Counter | handler, status | handler is the route template, or `unmatched`. `/metrics` itself is excluded. |
| api_request_duration_seconds | Histogram | handler | buckets .001 .0025 .005 .01 .025 .05 .1 .25 .5 1 2.5 |
| prediction_score | Histogram | none | buckets .01 .05 .1 .25 .5 .75 .9 .95 .98 .99 .994 .996 .998 1.0 (resolution near the 0.9943 threshold; revisit if the threshold moves) |
| predictions_total | Counter | none | |
| predictions_flagged_total | Counter | none | |
| predictions_unseen_sender_total | Counter | none | |
| prediction_log_failures_total | Counter | reason (`open`, `write`) | |
| prediction_log_written_total | Counter | none | needed by CI |
| prediction_log_enabled | Gauge | none | |
| model_threshold | Gauge | none | |
| model_info | Gauge, always 1 | model_version, bundle_sha256 | bundle_sha256 is `none` in registry mode |

- Cardinality stays bounded: about 5 handlers times a few status codes. Raw paths are never labels.
- An HTTP middleware counts requests; a 500 is counted before the exception is re-raised.
- `ServingMetadata` gets `bundle_sha256: str | None = field(default=None, compare=False)`, mirroring `bundle_versions`. `load_bundle_metadata` fills it with the sha256 of `manifest.json`.

## 5. Serving lock

- Add `prometheus-client` to `requirements-serving.in` and the pyproject `serving` extra (a test forces them to match).
- Add `prometheus-client==0.26.0` to `requirements-serving.constraints.txt`. It has no hard dependencies.
- Regenerate in place:
  `uv pip compile requirements-serving.in -c requirements-serving.constraints.txt --generate-hashes --python-version 3.12 --python-platform x86_64-manylinux_2_28 -o requirements-serving.lock`
- Expected diff: exactly one added package block (31 to 32 packages), header unchanged. Check with `git diff -U0 requirements-serving.lock | grep -E '^[-+][a-z]'`: one `+prometheus-client==0.26.0` line and no `-` lines. If anything else changes, run `git checkout requirements-serving.lock` and STOP.
- The six model pins stay unchanged (guarded by `test_model_relevant_pins_equal_the_training_environment`).
- In `tests/test_docker_files.py`, `prometheus-client` moves from `FORBIDDEN_IN_IMAGE` to required.

## 6. File-by-file changes

1. `SESSION_LOG.md`, its own `docs:` commit (decision 5).
2. `src/serving/prediction_log.py` (new): `PredictionRecord` and `PredictionLog` with `open`, `record`, `close`.
3. `src/serving/metrics.py` (new): the metrics above.
4. `src/serving/config.py`: `PREDICTION_LOG_DB: Path | None`, resolved against `REPO_ROOT`.
5. `src/serving/metadata.py` and `bundle.py`: the `bundle_sha256` field.
6. `src/serving/app.py`: lifespan creates metrics and the log and closes the log; request-counting middleware; `/predict` timed, records inside `try/except`, updates counters; the `/metrics` route.
7. `pyproject.toml`: decision 2.
8. The `.in`, constraints and lock files (section 5).
9. `docker/api/Dockerfile`: the `/predictions` directory (section 3).
10. `docker-compose.yml`: the named volume and env var (section 3).
11. `scripts/smoke_check_api.py`: also checks `/metrics` for `predictions_total 1.0` and `model_info{`.
12. `.github/workflows/ci.yml`, in the existing Docker job only (no job-name changes):
    - `docker compose config -q`
    - the smoke container gets `-v predlog:/predictions -e PREDICTION_LOG_DB=/predictions/predictions.db`
    - a step polls `prediction_log_written_total` and checks the table columns and row count with `docker exec api python -c "import sqlite3 ..."`
    - a step starts a second container with an unwritable log path and checks that `/predict` still returns 200 and `prediction_log_failures_total{reason="open"}` is above 0
13. Docs, only after verification: the M1 part of ADR-018 (including the privacy limitation and no pruning), cross-reference lines in ADR-015/016/017, a README monitoring section marked "M1 only", and the end-of-session log entry.

## 7. Tests

- `tests/test_prediction_log.py` (new): exact schema with no sender, hash or subject column; WAL mode on; a row round-trips; disabled when the path is None; an unopenable path (parent is a file) does not raise and counts `open`; reopening is rate-limited to once per 30 s; recovery when the path becomes valid; a simulated insert error counts `write` and later inserts still work; a read-only second connection reads while writes continue; `close` is idempotent; insert latency p99 measured and reported (stop if above 5 ms).
- `tests/test_metrics.py` (new): registries isolated; labels correct; 100 random 404 paths collapse to one label set; histogram buckets as specified; `model_info` labels right; output parses with the Prometheus text parser.
- `tests/test_serving.py` (additions): `/metrics` returns 200 with the right content type and changes after a predict; a 422 is counted; a raising `record` and an unusable path both still return 200 plus a failure count; a sentinel sender appears in neither `/metrics` nor the database bytes; a logging open failure does not abort startup, while a model failure still does.
- `tests/test_docker_files.py`: prometheus-client moves from forbidden to required; the Dockerfile creates `/predictions` owned by 10001; the CMD has no `--workers`; the compose test is updated for the read-write named volume with the root filesystem still read-only.
- `tests/test_bundle.py`: `bundle_sha256` equals the sha256 of `manifest.json`.
- `tests/test_smoke_check_api.py`: the new `/metrics` expectations.
- `tests/conftest.py`: the autouse fixture that disables the log path.
- Coverage floor stays at 90.

## 8. Verification (the user's terminal, in order, stopping after each)

1. Targeted tests: `pytest -q tests/test_prediction_log.py tests/test_metrics.py tests/test_serving.py tests/test_docker_files.py tests/test_bundle.py tests/test_smoke_check_api.py`
2. Lint: `black --check src tests scripts && ruff check src tests scripts && isort --check-only src tests scripts`
3. Lock: the regeneration command and the one-line diff check (section 5).
4. Full suite: `pytest -q -rs --cov=src --cov-report=term-missing`
5. Image: `docker build -f docker/api/Dockerfile -t email-priority-api:local .`
6. Run: `docker compose config -q`; `docker compose up -d api`; wait for healthy; three `curl -s -X POST localhost:8000/predict` calls with synthetic bodies (no real addresses); `curl -s localhost:8000/metrics | grep -E '^(api_requests_total|predictions_total|prediction_log_written_total|model_info)'`; the `docker compose exec api python -c "import sqlite3 ..."` row-count and column check; `docker compose exec api id -u` (not 0).
7. Failure mode: run the image with `--read-only --tmpfs /tmp -e MODEL_SOURCE=bundle -e MODEL_BUNDLE_DIR=/bundle -e PREDICTION_LOG_DB=/nonexistent/x.db -v "$PWD/serving_bundle:/bundle:ro" -p 127.0.0.1:8002:8000`; a predict on port 8002 must return 200 and `/metrics` must show `reason="open"` above 0.
8. Cleanup: `docker compose down`. Removing the volume is the user's call.

## M2 outline (not approved yet)

- Compose profile `monitoring` with `prometheus` and `grafana` services; `docker compose up api` starts neither.
- Pin exact image tags at M2 time. Ports bound to 127.0.0.1. Grafana admin password from `.env`, not a default.
- Fix the scrape target to `api:8000`.
- Dashboard JSON under `grafana/dashboards/` plus a dashboard provider.
- Panels: request rate and errors, latency percentiles, score histogram against the threshold, flagged rate, unseen-sender rate, log failures. Titles say "reference model" (ADR-013); no F1 on the dashboard.
- CI: steps in the existing Docker job (`docker compose --profile monitoring config -q` and a static check of the YAML and JSON).

## M3 outline (not approved yet)

- `scripts/build_drift_reference.py`: grouped_split on features.parquet, train split, only the 7 columns, capped and seeded like `evidently_baseline_task`; a sidecar with sha256, row count, seed and the model's split fingerprint. The drift service refuses to start on a mismatch (same no-fallback rule as the bundle). Gitignored, mounted read-only.
- A separate `docker/drift/Dockerfile` with its own hashed lock (Evidently never goes into the serving image). Size it with a short spike first.
- The drift service loops every `DRIFT_INTERVAL_SECONDS` over the last N rows for the current model version, opens the log read-only, reports "not evaluated" below a minimum row count, and serves its own `/metrics` (dataset drift flag, drift share, per-feature drift for the 7 features, window rows, last-run timestamp, failures).
- `src/monitoring/simulator.py` runs on the host only (the parquet holds addresses), replays the grouped_split test split through `/predict` at `--rate`, with `--limit` for smoke tests; scenarios `normal` and `drift` (synthetic unseen senders, off-hours and weekend timestamps).
- Expected results are hypotheses to be measured in M3: `normal` close to the offline baseline of 0/7 drifted columns; `drift` should flag sender_frequency, hour_of_day and day_of_week.
