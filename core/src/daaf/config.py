"""Central configuration management.

All configurable values live in ``core/configs/*.json``. This module locates the
project root (the folder that holds the six stage folders and ``core/``), loads
those files and exposes resolved, machine-independent paths. Nothing here
hardcodes an absolute path.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

# Fixed class order used everywhere: label id -> index in every probability vector.
CLASS_NAMES: tuple[str, ...] = ("Negative", "Neutral", "Positive")
ID_TO_LABEL: dict[int, str] = {i: name for i, name in enumerate(CLASS_NAMES)}
LABEL_TO_ID: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
NUM_CLASSES: int = len(CLASS_NAMES)
BRANCHES: tuple[str, ...] = ("vader", "distilbert", "emoji")

CONFIG_DIR = Path("core") / "configs"
CONFIG_FILES = {
    "project": "project_config.json",
    "preprocessing": "preprocessing_config.json",
    "model": "model_config.json",
    "emoji": "emoji_config.json",
    "fuzzy": "fuzzy_config.json",
    "fusion": "fusion_config.json",
}


def get_project_root() -> Path:
    """Return the project root.

    Resolution order: ``DAAF_PROJECT_ROOT`` environment variable, then the
    first parent of this file that contains ``core/configs/project_config.json``.
    """
    env = os.environ.get("DAAF_PROJECT_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / CONFIG_DIR / "project_config.json").is_file():
            return parent
    raise FileNotFoundError(
        "Could not locate the project root (core/configs/project_config.json). "
        "Set DAAF_PROJECT_ROOT to the project directory."
    )


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=None)
def _load_config_cached(name: str, root: str) -> dict:
    if name not in CONFIG_FILES:
        raise KeyError(f"Unknown config '{name}'. Known: {sorted(CONFIG_FILES)}")
    return load_json(Path(root) / CONFIG_DIR / CONFIG_FILES[name])


def load_config(name: str, root: Path | None = None) -> dict:
    """Load one of the JSON configuration files (returns a fresh copy)."""
    root = root or get_project_root()
    return json.loads(json.dumps(_load_config_cached(name, str(root))))


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved project paths (all derived from relative config entries)."""

    root: Path

    def _p(self, key: str) -> Path:
        rel = load_config("project", self.root)["paths"][key]
        return self.root / rel

    @property
    def configs(self) -> Path: return self.root / CONFIG_DIR
    @property
    def data_raw(self) -> Path: return self._p("data_raw")
    @property
    def data_model_inputs(self) -> Path: return self._p("data_model_inputs")
    @property
    def emoji_resource_dir(self) -> Path: return self._p("emoji_resource_dir")
    @property
    def nltk_data(self) -> Path: return self._p("nltk_data")
    @property
    def hf_cache(self) -> Path: return self._p("hf_cache")
    @property
    def models_vader(self) -> Path: return self._p("models_vader")
    @property
    def models_distilbert(self) -> Path: return self._p("models_distilbert")
    @property
    def models_emoji(self) -> Path: return self._p("models_emoji")
    @property
    def models_fuzzy(self) -> Path: return self._p("models_fuzzy")
    def stage_folder(self, stage: int) -> Path:
        """The stage's own folder, e.g. ``Stage_4_Sentiment_Engines/``."""
        return self.root / load_config("project", self.root)["stage_folders"][str(stage)]

    def stage_output(self, stage: int) -> Path:
        """Where the stage's notebook writes its results: ``<stage folder>/results/``."""
        path = self.stage_folder(stage) / "results"
        path.mkdir(parents=True, exist_ok=True)
        return path


def get_paths(root: Path | None = None) -> ProjectPaths:
    return ProjectPaths(root or get_project_root())


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and (if installed) PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # torch is optional for non-BERT modules
        pass
