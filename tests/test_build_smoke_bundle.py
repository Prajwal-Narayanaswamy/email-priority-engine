"""Tests for scripts/build_smoke_bundle.py (the CI synthetic bundle)."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import build_smoke_bundle as smoke
from src.features.columns import BEHAVIORAL_FEATURES
from src.serving import bundle
from src.serving.lookup import load_sender_lookup
from src.serving.metadata import REQUIRED_TAGS


def test_build_writes_a_bundle_the_real_loader_accepts(tmp_path: Path) -> None:
    out = tmp_path / "bundle"

    metadata = smoke.build_smoke_bundle(out)

    assert metadata.model_name == smoke.SMOKE_MODEL_NAME
    assert metadata.version == smoke.SMOKE_MODEL_VERSION
    assert metadata.threshold == smoke.SMOKE_THRESHOLD
    assert set(REQUIRED_TAGS) <= set(metadata.tags)
    assert bundle.load_bundle_metadata(out) == metadata
    assert load_sender_lookup(out / bundle.LOOKUP_FILE) == {
        smoke.SMOKE_SENDER: smoke.SMOKE_SENDER_FREQUENCY
    }


def test_the_bundled_model_scores_every_behavioral_feature(tmp_path: Path) -> None:
    import pandas as pd

    out = tmp_path / "bundle"
    smoke.build_smoke_bundle(out)
    model = bundle.load_bundle_model(out)

    row = pd.DataFrame([[1] * len(BEHAVIORAL_FEATURES)], columns=BEHAVIORAL_FEATURES)
    score = model.predict_proba(row)[0, 1]

    assert 0.0 <= score <= 1.0


def test_build_refuses_an_existing_output_directory(tmp_path: Path) -> None:
    out = tmp_path / "bundle"
    out.mkdir()

    with pytest.raises(FileExistsError):
        smoke.build_smoke_bundle(out)


def test_main_returns_zero_on_success_and_two_on_bad_usage(tmp_path: Path) -> None:
    assert smoke.main([str(tmp_path / "bundle")]) == 0
    assert (tmp_path / "bundle" / bundle.MANIFEST_FILE).is_file()
    assert smoke.main([]) == 2
    assert smoke.main(["one", "two"]) == 2
