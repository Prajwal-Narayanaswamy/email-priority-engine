"""Build a tiny synthetic serving bundle for the CI container smoke test.

No real data, registry or MLflow is involved: a small LightGBM model is trained
on random integers, the sender lookup holds one made-up address, and the bundle
is written in the real format (ADR-015) and then verified with the same loaders
the API uses at startup.

CI runs this INSIDE the serving image, so the model is serialized with exactly
the library versions the image installs (the hashed lock) and can be loaded there.
Only imports available in that image are used (no mlflow, click or tests).

    python scripts/build_smoke_bundle.py OUT_DIR      # OUT_DIR must not exist
"""

from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import skops.io
import yaml
from lightgbm import LGBMClassifier
from sklearn import __version__ as sklearn_version

from src.features.columns import BEHAVIORAL_FEATURES
from src.serving import bundle
from src.serving.lookup import build_header, save_sender_lookup
from src.serving.metadata import REQUIRED_TAGS, ServingMetadata
from src.serving.versions import runtime_versions

logger = logging.getLogger(__name__)

#: What the smoke check (scripts/smoke_check_api.py) expects the API to report.
SMOKE_MODEL_NAME = "email-priority"
SMOKE_MODEL_VERSION = "1"
SMOKE_THRESHOLD = 0.5
SMOKE_SENDER = "a@b.com"
SMOKE_SENDER_FREQUENCY = 3
SMOKE_LOOKUP_SIZE = 1


def _train_model() -> LGBMClassifier:
    """Fit a few-tree LightGBM model on random integer features."""
    rng = np.random.default_rng(0)
    columns = list(BEHAVIORAL_FEATURES)
    x = pd.DataFrame(rng.integers(0, 50, (200, len(columns))), columns=columns)
    y = (x.iloc[:, 0] + rng.integers(0, 30, 200) > 40).astype(int)
    return LGBMClassifier(n_estimators=5, min_child_samples=5, verbose=-1).fit(x, y)


def _metadata(lookup_sha256: str) -> ServingMetadata:
    """Complete metadata for the synthetic version (every required tag present)."""
    tags = {name: "smoke" for name in REQUIRED_TAGS}
    tags["tuned_threshold"] = str(SMOKE_THRESHOLD)
    tags["lookup_sha256"] = lookup_sha256
    return ServingMetadata(
        model_name=SMOKE_MODEL_NAME,
        version=SMOKE_MODEL_VERSION,
        alias="champion",
        threshold=SMOKE_THRESHOLD,
        lookup_sha256=lookup_sha256,
        tags=tags,
    )


def build_smoke_bundle(out_dir: Path) -> ServingMetadata:
    """Write a synthetic bundle to out_dir, verify it, and return its metadata.

    Raises:
        FileExistsError: if out_dir already exists (the bundle writer refuses).
        ServingStartupError: if the freshly written bundle fails verification.
    """
    with tempfile.TemporaryDirectory() as scratch:
        parts = Path(scratch)
        model_path = parts / "model.skops"
        skops.io.dump(_train_model(), model_path)
        flavor = {
            "pickled_model": "model.skops",
            "serialization_format": "skops",
            "sklearn_version": sklearn_version,
            "skops_trusted_types": skops.io.get_untrusted_types(file=model_path),
        }
        mlmodel_path = parts / "MLmodel"
        mlmodel_path.write_text(
            yaml.safe_dump({"flavors": {"sklearn": flavor}}), encoding="utf-8"
        )
        lookup_path = parts / "lookup.json"
        lookup_sha256 = save_sender_lookup(
            {SMOKE_SENDER: SMOKE_SENDER_FREQUENCY},
            lookup_path,
            build_header("0" * 64, SMOKE_SENDER_FREQUENCY),
        )
        metadata = _metadata(lookup_sha256)
        bundle.write_bundle(
            out_dir,
            metadata,
            mlmodel_path,
            model_path,
            lookup_path,
            runtime_versions(),
            ["synthetic smoke-test model, not for real use"],
        )
    verified = bundle.load_bundle_metadata(out_dir)
    bundle.load_bundle_model(out_dir)
    logger.info("Smoke bundle verified at %s (version %s)", out_dir, verified.version)
    return verified


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    logging.basicConfig(level=logging.INFO)
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        logger.error("usage: build_smoke_bundle.py OUT_DIR")
        return 2
    build_smoke_bundle(Path(args[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
