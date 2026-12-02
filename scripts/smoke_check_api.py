"""Assert that a running serving container answers /health, /model-info, /predict.

Standard library only, so CI can run it on the bare runner against the container
that serves the synthetic bundle from scripts/build_smoke_bundle.py. Exits 0 if
every check holds, 1 (listing each failure) otherwise.

    python scripts/smoke_check_api.py http://127.0.0.1:8000
"""

from __future__ import annotations

import json
import logging
import sys
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

# Keep in sync with scripts/build_smoke_bundle.py (a test enforces it; this file
# must not import it because the runner has no numpy/lightgbm).
EXPECTED_VERSION = "1"
EXPECTED_THRESHOLD = 0.5
EXPECTED_LOOKUP_SIZE = 1
SEEN_SENDER = "a@b.com"
TIMEOUT_SECONDS = 10


def _request(url: str, payload: dict[str, Any] | None = None) -> tuple[int, Any]:
    """GET (or POST a JSON payload to) url; return (status, parsed JSON body)."""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data else {}
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return response.status, json.loads(response.read())


def check_api(base_url: str) -> list[str]:
    """Return a list of failed expectations (empty when the API is healthy)."""
    base = base_url.rstrip("/")
    failures: list[str] = []

    def expect(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    try:
        status, health = _request(f"{base}/health")
        expect(status == 200, f"/health status {status}")
        expect(health.get("status") == "ok", f"/health body {health}")

        status, info = _request(f"{base}/model-info")
        expect(status == 200, f"/model-info status {status}")
        expect(
            info.get("model_version") == EXPECTED_VERSION,
            f"model_version {info.get('model_version')!r}",
        )
        expect(
            info.get("threshold") == EXPECTED_THRESHOLD,
            f"threshold {info.get('threshold')!r}",
        )
        expect(
            info.get("sender_lookup_size") == EXPECTED_LOOKUP_SIZE,
            f"sender_lookup_size {info.get('sender_lookup_size')!r}",
        )
        columns = info.get("feature_columns") or []
        expect(bool(columns), "feature_columns is empty")

        status, prediction = _request(
            f"{base}/predict",
            {
                "from": SEEN_SENDER,
                "subject": "URGENT: please respond",
                "date": "2001-09-14 14:05:43-07:00",
            },
        )
        expect(status == 200, f"/predict status {status}")
        score = prediction.get("score")
        expect(isinstance(score, float) and 0.0 <= score <= 1.0, f"score {score!r}")
        expect(
            prediction.get("sender_seen_in_training") is True,
            "the lookup sender was not recognised",
        )
        expect(
            set(prediction.get("features", {})) == set(columns),
            "predict features differ from /model-info feature_columns",
        )
    except Exception as exc:  # noqa: BLE001 - any transport/parse error is a failure
        failures.append(f"request failed: {exc!r}")
    return failures


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        logger.error("usage: smoke_check_api.py BASE_URL")
        return 2
    failures = check_api(args[0])
    for failure in failures:
        logger.error("FAIL: %s", failure)
    if failures:
        return 1
    logger.info("smoke check passed: /health, /model-info and /predict are OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
