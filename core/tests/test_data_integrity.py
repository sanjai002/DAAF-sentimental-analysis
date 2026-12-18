import pandas as pd
import pytest

from daaf.config import get_paths, load_config
from daaf.data_loading import make_sample_id
from daaf.data_validation import DataValidationError, alignment_report, assert_same_samples, validate_split_frame

PATHS = get_paths()
SPLITS = ("train", "validation", "test")
EXPECTED = load_config("project")["dataset"]["expected_counts"]


def test_sample_id_format():
    assert make_sample_id("train", 0) == "train_000001"
    assert make_sample_id("test", 12283) == "test_012284"


def test_validation_rejects_bad_labels_and_duplicate_ids():
    frame = pd.DataFrame({"sample_id": ["train_000001", "train_000001"], "split": "train",
                          "original_text": ["a", "b"], "label": [0, 5]})
    with pytest.raises(DataValidationError):
        validate_split_frame(frame, "train")


def test_alignment_report_detects_mismatch():
    ref = pd.DataFrame({"sample_id": ["a", "b"], "label": [0, 1], "split": "x"})
    other = pd.DataFrame({"sample_id": ["a", "c"], "label": [0, 1]})
    assert not alignment_report({"o": other}, ref)["aligned"].iloc[0]
    with pytest.raises(DataValidationError):
        assert_same_samples(ref, other, "o")


@pytest.mark.parametrize("split", SPLITS)
def test_raw_dataset(split):
    path = PATHS.data_raw / f"tweeteval_sentiment_{split}_raw.csv"
    if not path.is_file():
        pytest.skip("dataset not downloaded yet (run Stage 1)")
    frame = pd.read_csv(path, keep_default_na=False)
    summary = validate_split_frame(frame, split, "original_text", EXPECTED[split])
    assert summary["unique_ids"] == EXPECTED[split]


@pytest.mark.parametrize("split", SPLITS)
def test_stage_outputs_preserve_ids_labels_and_splits(split):
    s1, s2 = PATHS.stage_output(1) / f"{split}_processed.csv", PATHS.stage_output(2) / f"{split}_clean.csv"
    if not (s1.is_file() and s2.is_file()):
        pytest.skip("Stage 1/2 outputs missing")
    raw = pd.read_csv(PATHS.data_raw / f"tweeteval_sentiment_{split}_raw.csv", keep_default_na=False)
    p = pd.read_csv(s1, keep_default_na=False)
    c = pd.read_csv(s2, keep_default_na=False)
    for frame in (p, c):
        assert {"sample_id", "split", "original_text", "label"} <= set(frame.columns)
        assert_same_samples(raw, frame, split)
        assert (frame["split"] == split).all()
    assert {"processed_text"} <= set(p.columns) and {"processed_text", "clean_text"} <= set(c.columns)
    merged = raw.merge(c, on="sample_id", suffixes=("_raw", ""))
    assert (merged["original_text_raw"] == merged["original_text"]).all()


def test_branch_alignment_report():
    path = PATHS.stage_output(3) / "data_alignment_report.csv"
    if not path.is_file():
        pytest.skip("Stage 3 outputs missing")
    assert pd.read_csv(path)["aligned"].all()
