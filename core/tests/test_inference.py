"""End-to-end tests of the shared inference pipeline used by the Streamlit frontend."""

import numpy as np
import pytest

from daaf.config import CLASS_NAMES
from daaf.inference import NO_EMOJI_MESSAGE, InputValidationError


def test_model_initialisation(engine):
    assert engine.load_report.device in ("cpu", "cuda")
    assert engine.fusion.fusion_config.get("frozen") is True
    assert not engine.bert.model.training


@pytest.mark.parametrize("bad", ["", "   ", None])
def test_empty_input_rejected(engine, bad):
    with pytest.raises(InputValidationError):
        engine.analyse(bad)


def test_too_long_input_rejected(engine):
    with pytest.raises(InputValidationError):
        engine.analyse("a" * (engine.max_input_characters + 1))


def _check_result(r):
    assert r.final_sentiment in CLASS_NAMES
    assert np.isclose(sum(r.final_probabilities.values()), 1)
    w = r.dynamic_weights
    assert np.isclose(sum(w.values()), 1) and all(v >= 0 for v in w.values())
    assert all(0 <= v <= 1 for v in r.reliability.values())
    assert r.final_sentiment == CLASS_NAMES[int(np.argmax(list(r.final_probabilities.values())))]


def test_normal_text_without_emoji(engine):
    r = engine.analyse("This is the worst experience I have ever had.")
    _check_result(r)
    e = r.branches["emoji"]
    assert not r.emoji_evidence_available and not e.available and e.weight == 0 and e.probabilities is None
    assert e.status_message == NO_EMOJI_MESSAGE
    assert r.branches["vader"].details["raw_scores"]["compound"] < 0
    assert r.final_sentiment == "Negative"


def test_emoji_text(engine):
    r = engine.analyse("I absolutely love this product! 😍")
    _check_result(r)
    e = r.branches["emoji"]
    assert r.emoji_evidence_available and e.available and e.weight > 0
    assert e.details["detected_emojis"] == ["😍"] and e.details["recognized_emoji_count"] == 1
    assert r.final_sentiment == "Positive"


def test_unrecognized_emoji_reported(engine):
    r = engine.analyse("well 🫠")
    assert r.branches["emoji"].details["evidence_status"] == "unrecognized_only"
    assert r.branches["emoji"].weight == 0


def test_weights_adapt_to_input(engine):
    a = engine.analyse("The package arrived yesterday.").dynamic_weights
    b = engine.analyse("I LOVE IT!!! Best day ever!!!").dynamic_weights
    assert not np.allclose(list(a.values()), list(b.values()))


def test_result_serialisation_and_preprocessing(engine):
    r = engine.analyse("@someone check https://t.co/abc NOW!!! 😂")
    d = r.to_dict()
    assert d["processed_text"] == "@user check http NOW!!! 😂"
    assert set(d["branches"]) == {"vader", "distilbert", "emoji"} and "dynamic_weights" in d


def test_batch_matches_single(engine):
    texts = ["Not bad at all! 😊", "I expected better, but the result was disappointing."]
    batch = engine.analyse_batch(texts)
    for t, b in zip(texts, batch):
        s = engine.analyse(t)
        assert np.allclose(list(s.final_probabilities.values()), list(b.final_probabilities.values()), atol=1e-5)


def test_fuzzy_explanation(engine):
    r = engine.analyse("Great job 👏")
    trace = engine.explain_fuzzy(r)
    assert set(trace) <= {"vader", "distilbert", "emoji"} and "distilbert" in trace


def test_frontend_module_has_no_hardcoded_predictions():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[2] / "Stage_6_Evaluation_and_App" / "app.py").read_text(encoding="utf-8")
    assert "DAAFInference" in src and "engine.analyse(" in src
    assert "st.cache_resource" in src
