"""Dataset acquisition and stage-artifact loading.

TweetEval is downloaded once from the Hugging Face Hub repository
``cardiffnlp/tweet_eval`` (configuration ``sentiment``) and cached as CSV under
``core/data/raw``. Later calls read the local copy instead of downloading again.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from daaf.config import CLASS_NAMES, get_paths, load_config
from daaf.utils import get_logger, load_json, save_json

LOGGER = get_logger("daaf.data")

ID_COLUMN = "sample_id"
SPLIT_COLUMN = "split"
LABEL_COLUMN = "label"


def make_sample_id(split: str, index: int) -> str:
    """Stable ID: ``<split>_<6-digit 1-based row index in the official split>``."""
    return f"{split}_{index + 1:06d}"


def _dataset_revision(repo_id: str) -> dict[str, Any]:
    """Best-effort lookup of the Hub commit SHA of the dataset repository."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().dataset_info(repo_id)
        return {"sha": info.sha, "last_modified": str(getattr(info, "last_modified", ""))}
    except Exception as exc:  # network optional when a cache exists
        return {"sha": None, "error": f"{type(exc).__name__}: {exc}"}


def download_tweeteval(force: bool = False) -> dict[str, pd.DataFrame]:
    """Load the official TweetEval sentiment splits with stable sample IDs.

    Returns a dict ``split -> DataFrame[sample_id, split, original_text, label]``.
    The raw CSVs and a provenance manifest are written to ``core/data/raw``.
    """
    paths = get_paths()
    project = load_config("project")
    ds_cfg = project["dataset"]
    raw_dir = paths.data_raw
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_dir / "raw_manifest.json"
    files = {s: raw_dir / f"tweeteval_sentiment_{s}_raw.csv" for s in ds_cfg["splits"]}

    if not force and manifest_path.is_file() and all(p.is_file() for p in files.values()):
        LOGGER.info("Using cached raw TweetEval CSVs in %s", raw_dir)
        return {s: pd.read_csv(p, dtype={"original_text": str}, keep_default_na=False) for s, p in files.items()}

    from datasets import load_dataset

    LOGGER.info("Downloading %s (%s) from the Hugging Face Hub", ds_cfg["repository"], ds_cfg["configuration"])
    dataset = load_dataset(ds_cfg["repository"], ds_cfg["configuration"], cache_dir=str(paths.hf_cache))
    missing = [s for s in ds_cfg["splits"] if s not in dataset]
    if missing:
        raise RuntimeError(f"Official splits missing from the download: {missing}")

    label_feature = dataset["train"].features["label"]
    label_names = [n.lower() for n in getattr(label_feature, "names", [])]
    expected = [c.lower() for c in CLASS_NAMES]
    if label_names and label_names != expected:
        raise RuntimeError(f"Unexpected label order {label_names}; expected {expected}")

    frames: dict[str, pd.DataFrame] = {}
    for split in ds_cfg["splits"]:
        hf = dataset[split]
        frame = pd.DataFrame({
            ID_COLUMN: [make_sample_id(split, i) for i in range(len(hf))],
            SPLIT_COLUMN: split,
            "original_text": hf["text"],
            LABEL_COLUMN: hf["label"],
        })
        frame.to_csv(files[split], index=False, encoding="utf-8")
        frames[split] = frame

    manifest = {
        "repository": ds_cfg["repository"],
        "configuration": ds_cfg["configuration"],
        "revision": _dataset_revision(ds_cfg["repository"]),
        "datasets_fingerprints": {s: getattr(dataset[s], "_fingerprint", None) for s in ds_cfg["splits"]},
        "label_names": label_names,
        "counts": {s: len(f) for s, f in frames.items()},
        "expected_counts": ds_cfg["expected_counts"],
        "files": {s: p.name for s, p in files.items()},
        "sample_id_format": "<split>_<6-digit 1-based index within the official split>",
    }
    save_json(manifest, manifest_path)
    return frames


def raw_manifest() -> dict[str, Any]:
    return load_json(get_paths().data_raw / "raw_manifest.json")


def _read_stage_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required stage artifact not found: {path}. Run the previous stage first.")
    text_cols = {c: str for c in ("original_text", "processed_text", "clean_text")}
    return pd.read_csv(path, dtype=text_cols, keep_default_na=False)


def load_processed_split(split: str) -> pd.DataFrame:
    """Stage 1 output."""
    return _read_stage_csv(get_paths().stage_output(1) / f"{split}_processed.csv")


def load_clean_split(split: str) -> pd.DataFrame:
    """Stage 2 output (input to every later stage)."""
    return _read_stage_csv(get_paths().stage_output(2) / f"{split}_clean.csv")


def load_clean_splits(splits: tuple[str, ...] = ("train", "validation", "test")) -> dict[str, pd.DataFrame]:
    return {s: load_clean_split(s) for s in splits}
