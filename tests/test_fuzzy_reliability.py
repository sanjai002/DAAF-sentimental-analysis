import numpy as np
import pytest

from daaf.config import load_config
from daaf.fuzzy_reliability import FuzzyReliabilitySystem, MamdaniFIS, FuzzyRule, gaussmf, membership, trapmf, trimf


def test_membership_functions():
    x = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    assert np.allclose(trimf(x, 0, 0.5, 1), [0, 0.5, 1, 0.5, 0])
    assert np.allclose(trapmf(x, 0, 0, 0.25, 0.75), [1, 1, 0.5, 0, 0])
    assert np.allclose(trapmf(x, 0.25, 0.75, 1, 1), [0, 0, 0.5, 1, 1])
    assert np.isclose(gaussmf(np.array([0.5]), 0.5, 0.1)[0], 1)
    with pytest.raises(ValueError):
        membership(x, {"type": "trimf", "params": [0.5, 0.2, 1]})


def _simple_fis():
    terms = {"low": {"type": "trapmf", "params": [0, 0, 0.3, 0.6]}, "high": {"type": "trapmf", "params": [0.4, 0.7, 1, 1]}}
    rules = [FuzzyRule((("c", "high"),), "high"), FuzzyRule((("c", "low"),), "low")]
    return MamdaniFIS({"c": {"terms": terms}}, terms, rules)


def test_rule_execution_monotonic_and_in_range():
    fis = _simple_fis()
    out = fis.evaluate({"c": np.linspace(0, 1, 11)})
    assert np.all((out >= 0) & (out <= 1)) and np.all(np.diff(out) >= -1e-9) and out[-1] > out[0]


def test_invalid_inputs():
    fis = _simple_fis()
    with pytest.raises(ValueError):
        fis.evaluate({"c": [np.nan]})
    with pytest.raises(ValueError):
        fis.evaluate({})
    assert np.allclose(fis.evaluate({"c": [5.0]}), fis.evaluate({"c": [1.0]}))  # clipped to universe


@pytest.mark.parametrize("variant", ["confidence_only", "confidence_uncertainty", "with_agreement"])
def test_project_systems_range_and_reproducibility(variant):
    sysm = FuzzyReliabilitySystem(load_config("fuzzy"), variant)
    rng = np.random.default_rng(0)
    for branch, fis in sysm.systems.items():
        inputs = {k: rng.random(200) for k in fis.required_inputs}
        a, b = fis.evaluate(inputs), fis.evaluate(inputs)
        assert np.all((a >= 0) & (a <= 1)) and np.array_equal(a, b)


def test_bert_reliability_rule_reasoning():
    fis = FuzzyReliabilitySystem.from_project(variant="confidence_uncertainty").systems["distilbert"]
    hi = fis.evaluate({"confidence": [0.95], "certainty": [0.9], "margin": [0.9]})[0]
    lo = fis.evaluate({"confidence": [0.05], "certainty": [0.05], "margin": [0.02]})[0]
    assert hi > 0.75 and lo < 0.25


def test_emoji_low_coverage_reduces_reliability():
    fis = FuzzyReliabilitySystem.from_project(variant="confidence_uncertainty").systems["emoji"]
    base = {"confidence": [0.8], "evidence": [0.67], "consistency": [1.0], "polarity": [0.9]}
    good = fis.evaluate({**base, "coverage": [1.0]})[0]
    bad = fis.evaluate({**base, "coverage": [0.1]})[0]
    assert good > bad


def test_explain_trace():
    sysm = FuzzyReliabilitySystem.from_project()
    t = sysm.explain("vader", {"confidence": 0.6, "strength": 0.7, "polarity_gap": 0.4, "consistency": 1.0, "agreement": 1.0})
    assert 0 <= t["reliability"] <= 1 and len(t["rules"]) > 0


def test_matches_scikit_fuzzy_reference_implementation():
    """Cross-check the NumPy Mamdani engine against scikit-fuzzy on the project's DistilBERT rule base."""
    skfuzzy = pytest.importorskip("skfuzzy")
    from skfuzzy import control as ctrl

    cfg = load_config("fuzzy")
    sysm = FuzzyReliabilitySystem(cfg, "confidence_uncertainty")
    fis = sysm.systems["distilbert"]
    universe = np.linspace(0, 1, cfg["universe_resolution"])

    def mf(spec):
        return getattr(skfuzzy, spec["type"])(universe, spec["params"]) if spec["type"] != "gaussmf" else \
            skfuzzy.gaussmf(universe, *spec["params"])

    ants = {}
    for name in fis.required_inputs:
        a = ctrl.Antecedent(universe, name)
        for term, spec in fis.inputs[name].items():
            a[term] = mf(spec)
        ants[name] = a
    out = ctrl.Consequent(universe, "reliability", defuzzify_method="centroid")
    for term, spec in fis.output_terms.items():
        out[term] = mf(spec)
    rules = []
    for r in fis.rules:
        terms = [ants[v][t] for v, t in r.antecedents]
        expr = terms[0]
        for t in terms[1:]:
            expr = expr & t if r.operator == "AND" else expr | t
        rules.append(ctrl.Rule(expr, out[r.consequent]))
    sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))
    rng = np.random.default_rng(1)
    for _ in range(25):
        x = {k: float(rng.random()) for k in fis.required_inputs}
        for k, v in x.items():
            sim.input[k] = v
        sim.compute()
        ours = fis.evaluate({k: [v] for k, v in x.items()})[0]
        assert abs(ours - sim.output["reliability"]) < 0.02, (x, ours, sim.output["reliability"])
