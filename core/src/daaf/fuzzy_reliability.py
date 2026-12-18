"""Fuzzy reliability estimation (Mamdani inference, vectorised NumPy implementation).

For every branch a separate Mamdani system maps branch-specific confidence and
evidence indicators (all scaled to [0, 1]) to a reliability score in [0, 1]:

1. Fuzzification     - membership degree of every input in each linguistic term
                       (triangular / trapezoidal / Gaussian membership functions).
2. Rule evaluation   - firing strength = min (AND) or max (OR) of antecedent degrees,
                       multiplied by the rule weight.
3. Implication       - the consequent output set is clipped at the firing strength (min).
4. Aggregation       - clipped sets of all rules are combined with max.
5. Defuzzification   - centroid of the aggregated set over a discretised [0, 1] universe.

Reliability is an estimate of trustworthiness, not a probability of correctness.
Membership functions and rules are read from ``core/configs/fuzzy_config.json``;
rule *groups* (confidence / uncertainty / agreement) allow ablation variants.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from daaf.config import BRANCHES, NUM_CLASSES, load_config

# --------------------------------------------------------------------------- #
# Membership functions
# --------------------------------------------------------------------------- #
def trimf(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    x = np.asarray(x, float)
    left = np.ones_like(x) if b == a else (x - a) / (b - a)
    right = np.ones_like(x) if c == b else (c - x) / (c - b)
    y = np.minimum(left, right)
    y = np.where(x == b, 1.0, y)
    return np.clip(y, 0.0, 1.0)


def trapmf(x: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    x = np.asarray(x, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        left = np.where(b == a, (x >= a).astype(float), (x - a) / (b - a if b != a else 1.0))
        right = np.where(d == c, (x <= d).astype(float), (d - x) / (d - c if d != c else 1.0))
    y = np.minimum(np.minimum(left, 1.0), right)
    y = np.where((x >= b) & (x <= c), 1.0, y)
    return np.clip(y, 0.0, 1.0)


def gaussmf(x: np.ndarray, mean: float, sigma: float) -> np.ndarray:
    x = np.asarray(x, float)
    return np.exp(-0.5 * ((x - mean) / sigma) ** 2)


MEMBERSHIP_FUNCTIONS = {"trimf": (trimf, 3), "trapmf": (trapmf, 4), "gaussmf": (gaussmf, 2)}


def membership(x: np.ndarray, spec: Mapping[str, Any]) -> np.ndarray:
    kind = spec["type"]
    if kind not in MEMBERSHIP_FUNCTIONS:
        raise ValueError(f"Unsupported membership function {kind!r}")
    fn, n_params = MEMBERSHIP_FUNCTIONS[kind]
    params = list(spec["params"])
    if len(params) != n_params:
        raise ValueError(f"{kind} expects {n_params} parameters, got {params}")
    if kind in ("trimf", "trapmf") and params != sorted(params):
        raise ValueError(f"{kind} parameters must be non-decreasing: {params}")
    return fn(x, *params)


# --------------------------------------------------------------------------- #
# Mamdani inference system
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FuzzyRule:
    antecedents: tuple[tuple[str, str], ...]
    consequent: str
    operator: str = "AND"
    weight: float = 1.0
    group: str = "core"

    def describe(self) -> str:
        joined = f" {self.operator} ".join(f"{v} is {t}" for v, t in self.antecedents)
        w = "" if self.weight == 1.0 else f" (weight {self.weight})"
        return f"IF {joined} THEN reliability is {self.consequent}{w}"


class MamdaniFIS:
    """Vectorised Mamdani fuzzy inference system with one output variable."""

    def __init__(self, inputs: Mapping[str, Mapping[str, Any]], output_terms: Mapping[str, Mapping[str, Any]],
                 rules: list[FuzzyRule], resolution: int = 201, no_rule_fired_value: float = 0.0):
        if not rules:
            raise ValueError("A fuzzy system needs at least one rule")
        self.inputs = {name: dict(spec["terms"]) for name, spec in inputs.items()}
        self.output_terms = dict(output_terms)
        self.rules = list(rules)
        self.universe = np.linspace(0.0, 1.0, int(resolution))
        self.no_rule_fired_value = float(no_rule_fired_value)
        self._out_mf = {t: membership(self.universe, s) for t, s in self.output_terms.items()}
        for r in self.rules:
            if r.consequent not in self._out_mf:
                raise ValueError(f"Rule consequent {r.consequent!r} is not an output term")
            if r.operator not in ("AND", "OR"):
                raise ValueError(f"Unsupported rule operator {r.operator!r}")
            for var, term in r.antecedents:
                if var not in self.inputs or term not in self.inputs[var]:
                    raise ValueError(f"Rule references unknown input/term {var}/{term}")

    @property
    def required_inputs(self) -> list[str]:
        return sorted({v for r in self.rules for v, _ in r.antecedents})

    @staticmethod
    def _validate(name: str, values: Any) -> np.ndarray:
        arr = np.atleast_1d(np.asarray(values, dtype=float))
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Fuzzy input {name!r} contains NaN or infinite values")
        return np.clip(arr, 0.0, 1.0)

    def fuzzify(self, values: Mapping[str, Any]) -> dict[tuple[str, str], np.ndarray]:
        degrees: dict[tuple[str, str], np.ndarray] = {}
        for var in self.required_inputs:
            if var not in values:
                raise ValueError(f"Missing fuzzy input {var!r}")
            x = self._validate(var, values[var])
            for term, spec in self.inputs[var].items():
                degrees[(var, term)] = membership(x, spec)
        return degrees

    def firing_strengths(self, degrees: Mapping[tuple[str, str], np.ndarray]) -> np.ndarray:
        cols = []
        for r in self.rules:
            ants = np.stack([degrees[a] for a in r.antecedents])
            strength = ants.min(axis=0) if r.operator == "AND" else ants.max(axis=0)
            cols.append(strength * r.weight)
        return np.stack(cols, axis=1)  # (N, R)

    def evaluate(self, values: Mapping[str, Any], return_details: bool = False):
        degrees = self.fuzzify(values)
        firing = self.firing_strengths(degrees)
        n = firing.shape[0]
        aggregated = np.zeros((n, len(self.universe)))
        for j, r in enumerate(self.rules):
            clipped = np.minimum(firing[:, j:j + 1], self._out_mf[r.consequent][None, :])  # implication (min)
            np.maximum(aggregated, clipped, out=aggregated)                              # aggregation (max)
        area = aggregated.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            centroid = (aggregated * self.universe[None, :]).sum(axis=1) / area
        out = np.where(area > 1e-12, centroid, self.no_rule_fired_value)
        out = np.clip(out, 0.0, 1.0)
        if return_details:
            return out, {"degrees": degrees, "firing": firing, "aggregated": aggregated}
        return out


# --------------------------------------------------------------------------- #
# Branch reliability features
# --------------------------------------------------------------------------- #
def rescale_confidence(max_prob: np.ndarray) -> np.ndarray:
    """Map max class probability from [1/3, 1] to [0, 1]."""
    return np.clip((np.asarray(max_prob, float) - 1.0 / NUM_CLASSES) / (1.0 - 1.0 / NUM_CLASSES), 0.0, 1.0)


def _probs(frame: pd.DataFrame, prefix: str) -> np.ndarray:
    return frame[[f"{prefix}_probability_negative", f"{prefix}_probability_neutral",
                  f"{prefix}_probability_positive"]].to_numpy(float)


def agreement_features(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Fraction of *other available* branches that predict the same class as each branch."""
    preds = {"vader": frame["vader_predicted_label"].to_numpy(int),
             "distilbert": frame["bert_predicted_label"].to_numpy(int),
             "emoji": frame["emoji_predicted_label"].to_numpy(int)}
    avail = {"vader": np.ones(len(frame), bool), "distilbert": np.ones(len(frame), bool),
             "emoji": frame["emoji_evidence_available"].to_numpy(bool)}
    out = {}
    for b in BRANCHES:
        agree = np.zeros(len(frame)); count = np.zeros(len(frame))
        for o in BRANCHES:
            if o == b:
                continue
            m = avail[o] & avail[b]
            agree += (m & (preds[o] == preds[b])).astype(float)
            count += m.astype(float)
        out[b] = np.where(count > 0, agree / np.maximum(count, 1), 0.5)
    return out


def reliability_features(frame: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Compute every fuzzy input (scaled to [0, 1]) from the merged branch-output frame.

    Rows where the emoji branch is unavailable receive zeros for emoji features;
    those rows are excluded from fusion by the availability mask regardless.
    """
    pv, pb = _probs(frame, "vader"), _probs(frame, "bert")
    avail_e = frame["emoji_evidence_available"].to_numpy(bool)
    pe = np.nan_to_num(_probs(frame, "emoji"), nan=0.0)
    agree = agreement_features(frame)

    compound = frame["vader_compound"].to_numpy(float)
    vader = {
        "confidence": rescale_confidence(pv.max(axis=1)),
        "strength": np.abs(compound),
        "polarity_gap": np.abs(frame["vader_positive"].to_numpy(float) - frame["vader_negative"].to_numpy(float)),
        "consistency": (frame["vader_threshold_label"].to_numpy(int) == pv.argmax(axis=1)).astype(float),
        "agreement": agree["vader"],
    }
    sb = np.sort(pb, axis=1)
    pbc = np.clip(pb, 1e-12, 1.0)
    bert = {
        "confidence": rescale_confidence(pb.max(axis=1)),
        "certainty": 1.0 - (-(pbc * np.log(pbc)).sum(axis=1) / math.log(NUM_CLASSES)),
        "margin": sb[:, -1] - sb[:, -2],
        "agreement": agree["distilbert"],
    }
    recognized = frame["recognized_emoji_count"].to_numpy(float)
    emoji = {
        "confidence": np.where(avail_e, rescale_confidence(pe.max(axis=1)), 0.0),
        "evidence": np.where(avail_e, np.minimum(1.0, recognized / 3.0), 0.0),
        "coverage": np.where(avail_e, frame["lexicon_coverage"].to_numpy(float), 0.0),
        "consistency": np.where(avail_e, frame["sentiment_consistency"].to_numpy(float), 0.0),
        "polarity": np.where(avail_e, np.minimum(1.0, np.abs(frame["sentiment_balance"].to_numpy(float)) / 0.5), 0.0),
        "agreement": np.where(avail_e, agree["emoji"], 0.0),
    }
    return {"vader": {k: np.clip(v, 0, 1) for k, v in vader.items()},
            "distilbert": {k: np.clip(v, 0, 1) for k, v in bert.items()},
            "emoji": {k: np.clip(v, 0, 1) for k, v in emoji.items()}}


# --------------------------------------------------------------------------- #
# Project-level reliability system (one FIS per branch)
# --------------------------------------------------------------------------- #
class FuzzyReliabilitySystem:
    def __init__(self, config: Mapping[str, Any], variant: str | None = None):
        self.config = dict(config)
        self.variant = variant or config["default_variant"]
        if self.variant not in config["variants"]:
            raise ValueError(f"Unknown fuzzy variant {self.variant!r}; options: {list(config['variants'])}")
        groups = set(config["variants"][self.variant])
        self.systems: dict[str, MamdaniFIS] = {}
        for branch in BRANCHES:
            bcfg = config["branches"][branch]
            rules = [FuzzyRule(tuple((a["input"], a["is"]) for a in r["if"]), r["then"], r.get("operator", "AND"),
                               float(r.get("weight", 1.0)), r.get("group", "core"))
                     for r in bcfg["rules"] if r.get("group", "core") in groups]
            self.systems[branch] = MamdaniFIS(bcfg["inputs"], config["output"]["terms"], rules,
                                              config.get("universe_resolution", 201),
                                              config.get("no_rule_fired_value", 0.0))

    @classmethod
    def from_project(cls, variant: str | None = None, config: Mapping[str, Any] | None = None) -> "FuzzyReliabilitySystem":
        return cls(config or load_config("fuzzy"), variant)

    def estimate(self, features: Mapping[str, Mapping[str, np.ndarray]],
                 available: Mapping[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
        out = {}
        for branch, fis in self.systems.items():
            r = fis.evaluate(features[branch])
            if available is not None and branch in available:
                r = np.where(np.asarray(available[branch], bool), r, 0.0)
            out[branch] = r
        return out

    def explain(self, branch: str, features: Mapping[str, Any]) -> dict[str, Any]:
        """Detailed single-sample trace (fuzzified degrees, rule strengths) for the UI/notebooks."""
        fis = self.systems[branch]
        value, details = fis.evaluate({k: np.atleast_1d(v) for k, v in features.items()}, return_details=True)
        return {
            "reliability": float(value[0]),
            "inputs": {k: float(np.atleast_1d(features[k])[0]) for k in fis.required_inputs},
            "memberships": {f"{v}:{t}": float(d[0]) for (v, t), d in details["degrees"].items()},
            "rules": [{"rule": r.describe(), "group": r.group, "firing_strength": float(details["firing"][0, j])}
                      for j, r in enumerate(fis.rules)],
        }

    def rule_table(self) -> pd.DataFrame:
        rows = []
        for branch, fis in self.systems.items():
            for r in fis.rules:
                rows.append({"branch": branch, "group": r.group, "rule": r.describe(), "weight": r.weight})
        return pd.DataFrame(rows)
