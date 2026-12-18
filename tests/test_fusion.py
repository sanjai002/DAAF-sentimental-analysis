import numpy as np
import pandas as pd
import pytest

from daaf.config import CLASS_NAMES
from daaf.fusion import (DAAFFusion, FusionError, aggregate, compute_dynamic_weights, fuse_equal, fuse_with_weights,
                         merge_branch_outputs, simplex_grid, validate_probabilities)


def _probs():
    p = np.array([[[0.2, 0.3, 0.5], [0.1, 0.1, 0.8], [0.6, 0.2, 0.2]],
                  [[0.7, 0.2, 0.1], [0.3, 0.4, 0.3], [0.0, 0.0, 0.0]]])
    avail = np.array([[True, True, True], [True, True, False]])
    return p, avail


def test_probability_validation():
    p, a = _probs()
    v = validate_probabilities(p, a)
    assert np.allclose(v[a].sum(1), 1) and np.all(v[~a] == 0)
    bad = p.copy(); bad[0, 0] = [0.5, 0.5, 0.5]
    with pytest.raises(FusionError):
        validate_probabilities(bad, a)
    nan = p.copy(); nan[0, 1, 0] = np.nan
    with pytest.raises(FusionError):
        validate_probabilities(nan, a)


def test_weights_invariants():
    _, a = _probs()
    r = np.array([[0.8, 0.4, 0.2], [0.5, 0.5, 0.9]])
    w, fb = compute_dynamic_weights(r, a)
    assert np.all(w >= 0) and np.allclose(w.sum(1), 1)
    assert w[1, 2] == 0                                   # unavailable branch
    assert np.allclose(w[1, :2], [0.5, 0.5])              # renormalised over available branches
    assert np.allclose(w[0], np.array([0.8, 0.4, 0.2]) / 1.4)
    assert not fb.any()


def test_weights_are_sample_dependent():
    a = np.ones((2, 3), bool)
    w, _ = compute_dynamic_weights(np.array([[0.9, 0.1, 0.5], [0.1, 0.9, 0.5]]), a)
    assert not np.allclose(w[0], w[1])


def test_fallback_equal_weights():
    a = np.array([[True, True, False]])
    w, fb = compute_dynamic_weights(np.zeros((1, 3)), a)
    assert fb[0] and np.allclose(w, [[0.5, 0.5, 0.0]])


def test_invalid_reliability():
    a = np.ones((1, 3), bool)
    with pytest.raises(FusionError):
        compute_dynamic_weights(np.array([[1.5, 0.2, 0.2]]), a)
    with pytest.raises(FusionError):
        compute_dynamic_weights(np.array([[0.5, 0.5, 0.5]]), np.zeros((1, 3), bool))


def test_aggregation_and_label():
    p, a = _probs()
    p = validate_probabilities(p, a)
    w, _ = compute_dynamic_weights(np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]]), a)
    f = aggregate(p, w)
    assert np.allclose(f.sum(1), 1)
    assert np.allclose(f[0], p[0].mean(0)) and np.allclose(f[1], p[1, :2].mean(0))
    assert CLASS_NAMES[f[0].argmax()] == "Positive" and CLASS_NAMES[f[1].argmax()] == "Negative"
    assert np.allclose(fuse_equal(p, a), f)


def test_fixed_weights_and_grid():
    p, a = _probs()
    f = fuse_with_weights(validate_probabilities(p, a), a, np.array([0.0, 1.0, 0.0]))
    assert np.allclose(f[0], p[0, 1])
    g = simplex_grid(3, 0.5)
    assert len(g) == 6 and all(np.isclose(x.sum(), 1) for x in g)


def _frame(emoji_available):
    row = {"sample_id": "s1", "vader_positive": 0.5, "vader_negative": 0.0, "vader_neutral": 0.5, "vader_compound": 0.6,
           "vader_threshold_label": 2, "vader_probability_negative": 0.1, "vader_probability_neutral": 0.3,
           "vader_probability_positive": 0.6, "vader_predicted_label": 2,
           "bert_probability_negative": 0.05, "bert_probability_neutral": 0.15, "bert_probability_positive": 0.8,
           "bert_predicted_label": 2, "emoji_evidence_available": emoji_available,
           "recognized_emoji_count": 1 if emoji_available else 0, "lexicon_coverage": 1.0 if emoji_available else 0.0,
           "sentiment_consistency": 1.0 if emoji_available else 0.0, "sentiment_balance": 0.5 if emoji_available else 0.0,
           "emoji_probability_negative": 0.1 if emoji_available else np.nan,
           "emoji_probability_neutral": 0.2 if emoji_available else np.nan,
           "emoji_probability_positive": 0.7 if emoji_available else np.nan,
           "emoji_predicted_label": 2 if emoji_available else -1}
    return pd.DataFrame([row])


def test_daaf_engine_with_and_without_emoji():
    eng = DAAFFusion.from_project_config()
    with_e = eng.fuse_frame(_frame(True))
    without = eng.fuse_frame(_frame(False))
    assert with_e.weights[0, 2] > 0 and np.isclose(with_e.weights.sum(), 1)
    assert without.weights[0, 2] == 0 and np.isclose(without.weights[0, :2].sum(), 1)
    assert without.reliability[0, 2] == 0
    assert CLASS_NAMES[with_e.predictions[0]] == "Positive"
    sub = eng.fuse_frame(_frame(True), active_branches=("distilbert",))
    assert np.allclose(sub.weights, [[0, 1, 0]])


def test_merge_branch_outputs_by_id():
    v = pd.DataFrame({"sample_id": ["b", "a"], "split": "x", "gold_label": [1, 0], "v": [1, 2]})
    b = pd.DataFrame({"sample_id": ["a", "b"], "split": "x", "gold_label": [0, 1], "bb": [3, 4]})
    e = pd.DataFrame({"sample_id": ["a", "b"], "e": [5, 6]})
    m = merge_branch_outputs(v, b, e)
    assert m.set_index("sample_id").loc["a", ["v", "bb", "e"]].tolist() == [2, 3, 5]
    with pytest.raises(FusionError):
        merge_branch_outputs(v, b, e.iloc[:1])
