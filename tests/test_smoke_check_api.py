"""Tests for scripts/smoke_check_api.py against a real in-process uvicorn server."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator

import pytest
import uvicorn

from scripts import build_smoke_bundle as smoke
from scripts import smoke_check_api as check
from src.serving import config
from src.serving.app import app


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def live_url(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[str]:
    """Serve the synthetic bundle with the real app on a free local port."""
    bundle_dir = tmp_path_factory.mktemp("smoke") / "bundle"
    smoke.build_smoke_bundle(bundle_dir)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(config, "MODEL_SOURCE", "bundle")
        patch.setattr(config, "BUNDLE_DIR", bundle_dir)
        port = _free_port()
        server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
        )
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 30
        while not server.started:
            assert thread.is_alive(), "uvicorn exited during startup"
            assert time.monotonic() < deadline, "uvicorn did not start in 30 s"
            time.sleep(0.05)
        try:
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            thread.join(timeout=10)


def test_expected_values_match_the_bundle_builder() -> None:
    assert check.EXPECTED_VERSION == smoke.SMOKE_MODEL_VERSION
    assert check.EXPECTED_THRESHOLD == smoke.SMOKE_THRESHOLD
    assert check.EXPECTED_LOOKUP_SIZE == smoke.SMOKE_LOOKUP_SIZE
    assert check.SEEN_SENDER == smoke.SMOKE_SENDER


def test_check_api_passes_against_the_served_synthetic_bundle(live_url: str) -> None:
    assert check.check_api(live_url) == []


def test_check_api_reports_a_wrong_expectation(
    live_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(check, "EXPECTED_VERSION", "99")

    failures = check.check_api(live_url)

    assert any("model_version" in failure for failure in failures)


def test_check_api_reports_an_unreachable_server() -> None:
    failures = check.check_api(f"http://127.0.0.1:{_free_port()}")

    assert len(failures) == 1
    assert failures[0].startswith("request failed")


def test_main_exit_codes(live_url: str) -> None:
    assert check.main([live_url]) == 0
    assert check.main([f"http://127.0.0.1:{_free_port()}"]) == 1
    assert check.main([]) == 2


def test_check_api_reports_a_counter_that_does_not_move(
    live_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(check, "_predictions_total", lambda base: (5.0, "no series"))

    failures = check.check_api(live_url)

    assert any("predictions_total went 5.0 -> 5.0" in f for f in failures)
    assert any("model_info" in f for f in failures)
