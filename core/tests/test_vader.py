import numpy as np
import pandas as pd
import pytest

from daaf.vader_branch import RAW_COLUMNS, VaderEngine, VaderProbabilityMapper, vader_outputs


@pytest.fixture(scope="module")
def vader():
    return VaderEngine()


def test_raw_scores(vader):
    s = vader.score("I love this! It is great :)")
    assert set(s) == set(RAW_COLUMNS)
    assert s["vader_compound"] > 0.5
    assert abs(s["vader_positive"] + s["vader_negative"] + s["vader_neutral"] - 1) < 0.01
    assert vader.score("This is terrible and awful.")["vader_compound"] < -0.5


def test_threshold_labels(vader):
    assert list(vader.threshold_label([0.05, -0.05, 0.0, 0.049, -0.6])) == [2, 0, 1, 1, 0]


def test_capitalization_and_punctuation_affect_intensity(vader):
    assert vader.score("GOOD!!!")["vader_compound"] > vader.score("good")["vader_compound"]


def test_mapper_fit_and_probabilities(vader):
    texts = ["love it", "great day", "hate this", "awful service", "the bus left", "it is tuesday"] * 5
    labels = [2, 2, 0, 0, 1, 1] * 5
    mapper = VaderProbabilityMapper().fit(vader.score_many(texts), labels)
    out = vader_outputs(vader, mapper, ["wonderful!", "terrible", "a table"])
    probs = out[["vader_probability_negative", "vader_probability_neutral", "vader_probability_positive"]].to_numpy()
    assert probs.shape == (3, 3) and np.allclose(probs.sum(1), 1) and (probs >= 0).all()
    assert list(out["vader_predicted_label"]) == [2, 0, 1]


def test_saved_mapper_produces_three_classes(vader):
    try:
        mapper = VaderProbabilityMapper.load()
    except FileNotFoundError:
        pytest.skip("mapper not trained yet (Stage 4)")
    p = mapper.predict_proba(vader.score_many(["love", "hate", "chair"]))
    assert p.shape == (3, 3) and np.allclose(p.sum(1), 1)
