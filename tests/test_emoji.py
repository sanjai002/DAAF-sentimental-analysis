import numpy as np
import pytest

from daaf.emoji_branch import (STATUS_AVAILABLE, STATUS_NO_EMOJI, STATUS_UNRECOGNIZED, EmojiLexicon, EmojiSentimentModel,
                               canonical_emoji, compute_evidence, extract_emojis, lexicon_training_frame)
from conftest import PATHS


@pytest.fixture(scope="module")
def lexicon():
    return EmojiLexicon.from_project()


def test_lexicon_loaded_and_smoothed(lexicon):
    assert len(lexicon) == 969
    e = lexicon.lookup("😍")
    assert e is not None and np.isclose(e.p_negative + e.p_neutral + e.p_positive, 1) and e.score > 0.4


def test_extraction_keeps_sequences():
    assert extract_emojis("a 👨‍👩‍👧 b 👍🏽 c 🇮🇳") == ["👨‍👩‍👧", "👍🏽", "🇮🇳"]
    assert canonical_emoji("👍🏽") == "👍" and canonical_emoji("❤️") == "❤"


def test_repeated_and_combined_emojis(lexicon):
    ev = compute_evidence("love 😍😍😍 lol 😂", lexicon)
    assert ev.emoji_count == 4 and ev.unique_emoji_count == 2 and ev.repeated_emoji_count == 2 and ev.max_repetition == 3
    assert ev.positive_emoji_count >= 3 and ev.emoji_evidence_available


def test_known_and_modifier_lookup(lexicon):
    assert lexicon.lookup("👍🏽").match_type == "canonical"
    assert lexicon.lookup("👨‍👩‍👧").match_type in ("exact", "canonical", "zwj_components")


def test_negative_emojis(lexicon):
    ev = compute_evidence("ugh 😡💔", lexicon)
    assert ev.sentiment_balance < 0 and ev.negative_emoji_count == 2


def test_evidence_status(lexicon):
    assert compute_evidence("no emojis at all", lexicon).evidence_status == STATUS_NO_EMOJI
    unknown = compute_evidence("new emoji 🫠", lexicon)
    assert unknown.evidence_status == STATUS_UNRECOGNIZED and not unknown.emoji_evidence_available
    assert unknown.unknown_emoji_ratio == 1.0
    assert compute_evidence("ok 😊", lexicon).evidence_status == STATUS_AVAILABLE
    assert compute_evidence("", lexicon).emoji_count == 0


def test_training_frame_uses_annotation_counts(lexicon):
    frame = lexicon_training_frame(lexicon)
    assert set(frame["label"]) == {0, 1, 2} and (frame["sample_weight"] > 0).all()
    assert frame["emoji_evidence_available"].all()


def test_classifier_prediction_and_unavailable_branch():
    try:
        model = EmojiSentimentModel.load()
    except FileNotFoundError:
        pytest.skip("emoji classifier not trained yet (Stage 4)")
    out = model.predict(["so happy 😍😍", "heartbroken 💔😭", "plain text", "🫠"])
    cols = ["emoji_probability_negative", "emoji_probability_neutral", "emoji_probability_positive"]
    p = out[cols].to_numpy()
    assert np.allclose(p[:2].sum(1), 1) and np.isnan(p[2:]).all()          # no fabricated predictions
    assert out["emoji_predicted_label"].tolist()[0] == 2
    assert out["emoji_predicted_label"].tolist()[2:] == [-1, -1]
