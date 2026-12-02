"""Tests for src.serving.build_lookup (the CLI), on a tiny synthetic parquet."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from src.serving import build_lookup, config
from src.serving.lookup import file_sha256, load_lookup


def _write_features(path: Path, frequencies: list[int]) -> Path:
    """Write a 4-row feature frame; the third sender repeats the first one."""
    frame = pd.DataFrame(
        {
            "from": [
                "Kenneth Lay <Kenneth.Lay@enron.com>",
                "jane.doe@example.com",
                "kenneth.lay@enron.com",
                "bob.smith@example.com",
            ],
            "sender_frequency": frequencies,
        }
    )
    frame.to_parquet(path, index=False)
    return path


@pytest.fixture
def features(tmp_path: Path) -> Path:
    """Consistent frequencies: a normalized sender always has the same value."""
    return _write_features(tmp_path / "features.parquet", [7, 2, 7, 1])


def test_cli_writes_a_lookup_with_a_matching_header(
    features: Path, tmp_path: Path
) -> None:
    output = tmp_path / "out" / "sender_frequency.json"
    result = CliRunner().invoke(
        build_lookup.main, ["--features", str(features), "--output", str(output)]
    )

    assert result.exit_code == 0, result.output
    loaded = load_lookup(output)
    assert loaded.senders == {
        "kenneth.lay@enron.com": 7,
        "jane.doe@example.com": 2,
        "bob.smith@example.com": 1,
    }
    assert loaded.header["parquet_sha256"] == file_sha256(features)
    assert loaded.header["row_count"] == 4


def test_cli_defaults_the_output_to_the_configured_path(
    features: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "configured.json"
    monkeypatch.setattr(config, "SENDER_LOOKUP_PATH", target)

    result = CliRunner().invoke(build_lookup.main, ["--features", str(features)])

    assert result.exit_code == 0, result.output
    assert load_lookup(target).header["row_count"] == 4


def test_cli_rejects_a_missing_features_file(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        build_lookup.main, ["--features", str(tmp_path / "absent.parquet")]
    )

    assert result.exit_code == 2
    assert "absent.parquet" in result.output


def test_cli_fails_and_writes_nothing_on_inconsistent_frequencies(
    tmp_path: Path,
) -> None:
    features = _write_features(tmp_path / "bad.parquet", [7, 2, 8, 1])
    output = tmp_path / "never.json"

    result = CliRunner().invoke(
        build_lookup.main, ["--features", str(features), "--output", str(output)]
    )

    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
    assert not output.exists()
