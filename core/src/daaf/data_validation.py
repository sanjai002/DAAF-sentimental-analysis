"""Dataset integrity checks used by the notebooks and the test-suite."""

from __future__ import annotations

from typing import Iterable

import pandas as pd

from daaf.config import CLASS_NAMES

VALID_LABELS = set(range(len(CLASS_NAMES)))


class DataValidationError(ValueError):
    """Raised when a dataset artifact violates an integrity rule."""


def require_columns(frame: pd.DataFrame, columns: Iterable[str], name: str = "frame") -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise DataValidationError(f"{name}: missing required columns {missing}")


def validate_split_frame(frame: pd.DataFrame, split: str, text_column: str = "original_text",
                         expected_count: int | None = None) -> dict:
    """Validate IDs, split membership and labels of one split; return a summary."""
    require_columns(frame, ["sample_id", "split", "label", text_column], split)
    if expected_count is not None and len(frame) != expected_count:
        raise DataValidationError(f"{split}: expected {expected_count} rows, found {len(frame)}")
    if frame["sample_id"].duplicated().any():
        raise DataValidationError(f"{split}: duplicated sample IDs")
    if not frame["sample_id"].astype(str).str.startswith(f"{split}_").all():
        raise DataValidationError(f"{split}: sample IDs do not carry the split prefix")
    if set(frame["split"].unique()) != {split}:
        raise DataValidationError(f"{split}: unexpected split values {set(frame['split'].unique())}")
    labels = pd.to_numeric(frame["label"], errors="coerce")
    if labels.isna().any():
        raise DataValidationError(f"{split}: non-numeric or missing labels")
    bad = set(labels.astype(int).unique()) - VALID_LABELS
    if bad:
        raise DataValidationError(f"{split}: invalid labels {bad}")
    return {
        "split": split,
        "rows": int(len(frame)),
        "unique_ids": int(frame["sample_id"].nunique()),
        "label_counts": {CLASS_NAMES[k]: int(v) for k, v in labels.astype(int).value_counts().sort_index().items()},
        "missing_text": int((frame[text_column].astype(str).str.len() == 0).sum()),
    }


def assert_same_samples(reference: pd.DataFrame, other: pd.DataFrame, name: str,
                        check_labels: bool = True) -> None:
    """Assert that ``other`` holds exactly the samples (and labels) of ``reference``, matched by ID."""
    ref_ids, oth_ids = set(reference["sample_id"]), set(other["sample_id"])
    if ref_ids != oth_ids:
        raise DataValidationError(
            f"{name}: sample-ID mismatch (missing={len(ref_ids - oth_ids)}, extra={len(oth_ids - ref_ids)})")
    if check_labels and "label" in other.columns:
        merged = reference[["sample_id", "label"]].merge(
            other[["sample_id", "label"]], on="sample_id", suffixes=("_ref", "_other"))
        mismatched = (merged["label_ref"].astype(int) != merged["label_other"].astype(int)).sum()
        if mismatched:
            raise DataValidationError(f"{name}: {mismatched} labels differ from the reference")


def alignment_report(frames: dict[str, pd.DataFrame], reference: pd.DataFrame) -> pd.DataFrame:
    """ID-based alignment report of several branch frames against a reference split frame."""
    rows = []
    ref = reference.set_index("sample_id")
    for name, frame in frames.items():
        f = frame.set_index("sample_id")
        common = ref.index.intersection(f.index)
        label_match = None
        if "label" in f.columns:
            label_match = int((ref.loc[common, "label"].astype(int) == f.loc[common, "label"].astype(int)).sum())
        split_match = None
        if "split" in f.columns:
            split_match = int((ref.loc[common, "split"] == f.loc[common, "split"]).sum())
        rows.append({
            "branch_input": name,
            "reference_rows": len(ref),
            "branch_rows": len(f),
            "common_ids": len(common),
            "missing_ids": len(ref.index.difference(f.index)),
            "extra_ids": len(f.index.difference(ref.index)),
            "label_matches": label_match,
            "split_matches": split_match,
            "same_row_order": bool(len(f) == len(ref) and (f.index == ref.index).all()),
            "aligned": bool(len(common) == len(ref) == len(f)
                            and (label_match is None or label_match == len(ref))),
        })
    return pd.DataFrame(rows)


def cross_split_overlap(frames: dict[str, pd.DataFrame], text_column: str) -> pd.DataFrame:
    """Count exact text overlaps between every pair of splits."""
    rows = []
    names = list(frames)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ta = frames[a][[text_column, "label"]]
            tb = frames[b][[text_column, "label"]]
            shared = set(ta[text_column]) & set(tb[text_column])
            merged = ta[ta[text_column].isin(shared)].drop_duplicates().merge(
                tb[tb[text_column].isin(shared)].drop_duplicates(), on=text_column, suffixes=(f"_{a}", f"_{b}"))
            conflicting = int((merged[f"label_{a}"] != merged[f"label_{b}"]).sum())
            rows.append({
                "split_a": a, "split_b": b, "text_column": text_column,
                "shared_unique_texts": len(shared),
                f"rows_in_a": int(ta[text_column].isin(shared).sum()),
                f"rows_in_b": int(tb[text_column].isin(shared).sum()),
                "shared_texts_with_conflicting_labels": conflicting,
            })
    return pd.DataFrame(rows)
