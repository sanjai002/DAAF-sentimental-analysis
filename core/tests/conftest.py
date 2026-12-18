"""Shared fixtures. Tests that need trained artefacts are skipped (not failed) when they are missing."""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("DAAF_PROJECT_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "core" / "src"))

from daaf.config import get_paths  # noqa: E402

PATHS = get_paths()


def artefacts_ready() -> bool:
    return all([
        (PATHS.models_vader / "vader_probability_mapper.joblib").is_file(),
        (PATHS.models_distilbert / "best_model" / "config.json").is_file(),
        (PATHS.models_emoji / "emoji_classifier.joblib").is_file(),
        (PATHS.models_fuzzy / "fusion_config_frozen.json").is_file(),
    ])


requires_models = pytest.mark.skipif(not artefacts_ready(), reason="trained artefacts missing: run Stages 1-5")


@pytest.fixture(scope="session")
def engine():
    if not artefacts_ready():
        pytest.skip("trained artefacts missing: run Stages 1-5")
    from daaf.inference import DAAFInference

    return DAAFInference(device="cpu")
