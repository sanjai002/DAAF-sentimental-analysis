"""DAAF - Dynamic Adaptive Aggregation Fusion (single production implementation).

    w_i     = a_i * pi_i * r_i^gamma / ( sum_j a_j * pi_j * r_j^gamma + epsilon )
    P_DAAF  = w_v * P_v + w_b * P_b + w_e * P_e
    label   = argmax(P_DAAF)

* ``a_i``  - branch availability (the emoji branch is unavailable without usable evidence)
* ``r_i``  - per-input fuzzy reliability in [0, 1]
* ``pi_i`` - optional branch prior (1.0 = plain normalised reliability weighting)
* ``gamma``- optional reliability sharpening exponent (1.0 = plain weighting)

Guarantees: weights are non-negative, unavailable branches get exactly zero
weight, available weights are renormalised to sum to one, and when every
available reliability is negligible the documented fallback (equal weights
over available branches) is used. Fused vectors are validated to be finite and
normalised. The notebooks and the frontend all call this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from daaf.config import BRANCHES, CLASS_NAMES, NUM_CLASSES, get_paths, load_config
from daaf.fuzzy_reliability import FuzzyReliabilitySystem, reliability_features, rescale_confidence
from daaf.utils import load_json, save_json

PROB_PREFIX = {"vader": "vader", "distilbert": "bert", "emoji": "emoji"}
FROZEN_FUSION_FILE = "fusion_config_frozen.json"
FROZEN_FUZZY_FILE = "fuzzy_config_frozen.json"


class FusionError(ValueError):
    """Raised for invalid fusion inputs."""


# --------------------------------------------------------------------------- #
# Array-level primitives
# --------------------------------------------------------------------------- #
def validate_probabilities(probs: np.ndarray, available: np.ndarray, atol: float = 1e-4) -> np.ndarray:
    """Check/clean a (N, B, C) probability tensor. Unavailable entries are set to 0.

    Available vectors must be finite, non-negative and sum to 1 (within ``atol``);
    tiny numerical drift is renormalised.
    """
    probs = np.array(probs, dtype=float, copy=True)
    available = np.asarray(available, bool)
    if probs.ndim != 3 or probs.shape[2] != NUM_CLASSES or probs.shape[:2] != available.shape:
        raise FusionError(f"Expected probs (N, B, {NUM_CLASSES}) matching availability {available.shape}, got {probs.shape}")
    av = probs[available]
    if not np.all(np.isfinite(av)):
        raise FusionError("Available branch probabilities contain NaN/inf")
    if np.any(av < -1e-9):
        raise FusionError("Available branch probabilities contain negative values")
    sums = av.sum(axis=1)
    if np.any(np.abs(sums - 1.0) > atol):
        raise FusionError(f"Available branch probabilities are not normalised (sums range {sums.min():.4f}-{sums.max():.4f})")
    av = np.clip(av, 0.0, None)
    probs[available] = av / av.sum(axis=1, keepdims=True)
    probs[~available] = 0.0
    return probs


def compute_dynamic_weights(reliability: np.ndarray, available: np.ndarray, priors: np.ndarray | None = None,
                            gamma: float = 1.0, epsilon: float = 1e-9,
                            negligible_threshold: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample normalised weights over available branches.

    Returns ``(weights (N, B), fallback_used (N,))``.
    """
    r = np.asarray(reliability, float)
    a = np.asarray(available, bool)
    if r.shape != a.shape:
        raise FusionError("reliability and availability must have the same shape")
    if not np.all(np.isfinite(r[a])):
        raise FusionError("Reliability of an available branch is NaN/inf")
    if np.any((r[a] < -1e-9) | (r[a] > 1 + 1e-9)):
        raise FusionError("Reliability values must lie in [0, 1]")
    if not np.all(a.any(axis=1)):
        raise FusionError("At least one branch must be available for every sample")
    pri = np.ones(r.shape[1]) if priors is None else np.asarray(priors, float)
    if np.any(pri < 0):
        raise FusionError("Branch priors must be non-negative")
    raw = np.where(a, pri[None, :] * np.power(np.clip(r, 0.0, 1.0), gamma), 0.0)
    total = raw.sum(axis=1, keepdims=True)
    fallback = (total[:, 0] <= negligible_threshold)
    weights = raw / (total + epsilon)
    # Fallback: equal weights across available branches.
    equal = a / a.sum(axis=1, keepdims=True)
    weights = np.where(fallback[:, None], equal, weights)
    # Exact renormalisation (epsilon only guards the division).
    weights = np.where(a, weights, 0.0)
    weights = weights / weights.sum(axis=1, keepdims=True)
    return weights, fallback


def aggregate(probs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """P_DAAF = sum_i w_i * P_i for every sample; returns (N, C)."""
    fused = np.einsum("nb,nbc->nc", np.asarray(weights, float), np.asarray(probs, float))
    sums = fused.sum(axis=1, keepdims=True)
    if not np.all(np.isfinite(fused)) or np.any(np.abs(sums - 1.0) > 1e-6):
        raise FusionError("Fused probability vector is not a valid distribution")
    return fused / sums


# --------------------------------------------------------------------------- #
# Frame helpers
# --------------------------------------------------------------------------- #
def branch_tensors(frame: pd.DataFrame, branches: tuple[str, ...] = BRANCHES) -> tuple[np.ndarray, np.ndarray]:
    """(N, B, C) probabilities and (N, B) availability from the merged branch frame."""
    n = len(frame)
    probs = np.zeros((n, len(branches), NUM_CLASSES))
    avail = np.zeros((n, len(branches)), bool)
    for j, b in enumerate(branches):
        p = PROB_PREFIX[b]
        cols = [f"{p}_probability_{c.lower()}" for c in CLASS_NAMES]
        probs[:, j, :] = frame[cols].to_numpy(float)
        avail[:, j] = frame["emoji_evidence_available"].to_numpy(bool) if b == "emoji" else True
    probs = np.nan_to_num(probs, nan=0.0)
    return probs, avail


def confidence_reliability(probs: np.ndarray, available: np.ndarray) -> np.ndarray:
    """Baseline (no fuzzy inference): reliability = rescaled max class probability."""
    return np.where(available, rescale_confidence(probs.max(axis=2)), 0.0)


@dataclass
class FusionOutput:
    fused: np.ndarray
    predictions: np.ndarray
    weights: np.ndarray
    reliability: np.ndarray
    available: np.ndarray
    fallback: np.ndarray
    branches: tuple[str, ...] = BRANCHES

    def to_frame(self, sample_ids=None) -> pd.DataFrame:
        d: dict[str, Any] = {}
        if sample_ids is not None:
            d["sample_id"] = list(sample_ids)
        for j, b in enumerate(self.branches):
            d[f"{b}_available"] = self.available[:, j]
            d[f"{b}_reliability"] = self.reliability[:, j]
            d[f"{b}_weight"] = self.weights[:, j]
        for i, c in enumerate(CLASS_NAMES):
            d[f"daaf_probability_{c.lower()}"] = self.fused[:, i]
        d["daaf_predicted_label"] = self.predictions
        d["daaf_predicted_sentiment"] = [CLASS_NAMES[i] for i in self.predictions]
        d["daaf_confidence"] = self.fused.max(axis=1)
        d["fallback_used"] = self.fallback
        return pd.DataFrame(d)


# --------------------------------------------------------------------------- #
# Production engine
# --------------------------------------------------------------------------- #
@dataclass
class DAAFFusion:
    """Fuzzy-reliability DAAF engine with a (frozen) fusion configuration."""

    fusion_config: dict[str, Any]
    fuzzy_config: dict[str, Any]
    reliability_system: FuzzyReliabilitySystem = field(init=False)

    def __post_init__(self) -> None:
        self.reliability_system = FuzzyReliabilitySystem(self.fuzzy_config, self.fusion_config["fuzzy_variant"])

    # -- construction ------------------------------------------------------- #
    @classmethod
    def from_project_config(cls, **overrides: Any) -> "DAAFFusion":
        fusion = {**load_config("fusion"), **overrides}
        return cls(fusion, load_config("fuzzy"))

    @classmethod
    def load_frozen(cls, directory: Path | None = None) -> "DAAFFusion":
        directory = directory or get_paths().models_fuzzy
        fpath, zpath = directory / FROZEN_FUSION_FILE, directory / FROZEN_FUZZY_FILE
        if not fpath.is_file() or not zpath.is_file():
            raise FileNotFoundError(f"Frozen DAAF configuration not found in {directory}. Run Stage 5.")
        return cls(load_json(fpath), load_json(zpath))

    def freeze(self, directory: Path | None = None, extra: Mapping[str, Any] | None = None) -> Path:
        directory = directory or get_paths().models_fuzzy
        cfg = {**self.fusion_config, "frozen": True, **(extra or {})}
        save_json(self.fuzzy_config, directory / FROZEN_FUZZY_FILE)
        return save_json(cfg, directory / FROZEN_FUSION_FILE)

    # -- inference ---------------------------------------------------------- #
    @property
    def priors(self) -> np.ndarray:
        p = self.fusion_config.get("branch_priors", {})
        return np.array([float(p.get(b, 1.0)) for b in BRANCHES])

    def reliabilities(self, frame: pd.DataFrame, available: np.ndarray) -> tuple[np.ndarray, dict]:
        feats = reliability_features(frame)
        rel = self.reliability_system.estimate(feats, {b: available[:, j] for j, b in enumerate(BRANCHES)})
        return np.column_stack([rel[b] for b in BRANCHES]), feats

    def fuse_frame(self, frame: pd.DataFrame, active_branches: tuple[str, ...] | None = None) -> FusionOutput:
        """Fuse a merged branch frame. ``active_branches`` restricts fusion to a subset (ablations)."""
        probs, avail = branch_tensors(frame)
        if active_branches is not None:
            unknown = set(active_branches) - set(BRANCHES)
            if unknown or not active_branches:
                raise FusionError(f"Invalid active branches {active_branches}")
            avail = avail & np.array([b in active_branches for b in BRANCHES])[None, :]
            keep = avail.any(axis=1)
            if not keep.all():
                raise FusionError("Some samples have no available branch in the requested subset")
        probs = validate_probabilities(probs, avail)
        reliability, _ = self.reliabilities(frame, avail)
        cfg = self.fusion_config
        weights, fallback = compute_dynamic_weights(
            reliability, avail, self.priors, float(cfg.get("reliability_exponent", 1.0)),
            float(cfg.get("epsilon", 1e-9)), float(cfg.get("negligible_reliability_threshold", 1e-6)))
        fused = aggregate(probs, weights)
        return FusionOutput(fused, fused.argmax(axis=1), weights, reliability, avail, fallback)


# --------------------------------------------------------------------------- #
# Baseline fusion strategies (used for comparisons in Stages 5 and 6)
# --------------------------------------------------------------------------- #
def fuse_with_weights(probs: np.ndarray, avail: np.ndarray, base_weights: np.ndarray) -> np.ndarray:
    """Fixed (sample-independent) weights, renormalised over available branches."""
    w, _ = compute_dynamic_weights(np.broadcast_to(np.ones(len(base_weights)), avail.shape), avail,
                                   priors=np.asarray(base_weights, float))
    return aggregate(probs, w)


def fuse_equal(probs: np.ndarray, avail: np.ndarray) -> np.ndarray:
    return fuse_with_weights(probs, avail, np.ones(avail.shape[1]))


def fuse_confidence(probs: np.ndarray, avail: np.ndarray, priors: np.ndarray | None = None,
                    gamma: float = 1.0) -> np.ndarray:
    w, _ = compute_dynamic_weights(confidence_reliability(probs, avail), avail, priors, gamma)
    return aggregate(probs, w)


def simplex_grid(n: int, step: float) -> list[np.ndarray]:
    """All weight vectors on the n-simplex with the given step."""
    k = int(round(1.0 / step))
    out = []
    def rec(prefix, remaining, depth):
        if depth == n - 1:
            out.append(np.array(prefix + [remaining]) / k)
            return
        for i in range(remaining + 1):
            rec(prefix + [i], remaining - i, depth + 1)
    rec([], k, 0)
    return out


# --------------------------------------------------------------------------- #
# Branch-output merging and validation-set tuning helpers (Stage 5)
# --------------------------------------------------------------------------- #
def merge_branch_outputs(vader: pd.DataFrame, bert: pd.DataFrame, emoji: pd.DataFrame) -> pd.DataFrame:
    """Join the three per-branch prediction frames on ``sample_id`` (never on row position)."""
    ids = [set(f["sample_id"]) for f in (vader, bert, emoji)]
    if not (ids[0] == ids[1] == ids[2]):
        raise FusionError("Branch prediction files do not contain the same sample IDs")
    base_cols = [c for c in ("sample_id", "split", "gold_label") if c in vader.columns]
    drop = lambda f: f.drop(columns=[c for c in ("split", "gold_label") if c in f.columns])
    merged = vader.merge(drop(bert), on="sample_id", validate="one_to_one")
    merged = merged.merge(drop(emoji), on="sample_id", validate="one_to_one")
    return merged[base_cols + [c for c in merged.columns if c not in base_cols]]


def tune_daaf(frame: pd.DataFrame, y_true: np.ndarray, fusion_config: Mapping[str, Any],
              fuzzy_config: Mapping[str, Any], tunable_priors: tuple[str, ...] = ("vader",)) -> pd.DataFrame:
    """Grid search of fuzzy variant x reliability exponent x branch priors (DistilBERT prior fixed at 1).

    Only priors listed in ``tunable_priors`` are searched; the others stay at 1.0
    (e.g. the emoji prior cannot be tuned when the tuning split has no emoji evidence).
    """
    from itertools import product

    from sklearn.metrics import f1_score

    t = fusion_config["tuning"]
    probs, avail = branch_tensors(frame)
    probs = validate_probabilities(probs, avail)
    feats = reliability_features(frame)
    rows = []
    for variant in t["fuzzy_variants"]:
        system = FuzzyReliabilitySystem(fuzzy_config, variant)
        rel_d = system.estimate(feats, {b: avail[:, j] for j, b in enumerate(BRANCHES)})
        rel = np.column_stack([rel_d[b] for b in BRANCHES])
        for gamma in t["reliability_exponents"]:
            for combo in product(t["prior_grid"], repeat=len(tunable_priors)):
                pri = {b: 1.0 for b in BRANCHES}
                pri.update(dict(zip(tunable_priors, combo)))
                w, fb = compute_dynamic_weights(rel, avail, np.array([pri[b] for b in BRANCHES]), gamma)
                pred = aggregate(probs, w).argmax(axis=1)
                rows.append({"fuzzy_variant": variant, "reliability_exponent": gamma,
                             **{f"prior_{b}": pri[b] for b in BRANCHES},
                             "macro_f1": f1_score(y_true, pred, average="macro"),
                             "accuracy": float((pred == y_true).mean()),
                             "mean_weight_vader": float(w[:, 0].mean()), "mean_weight_distilbert": float(w[:, 1].mean()),
                             "weight_std_vader": float(w[:, 0].std()), "fallback_rate": float(fb.mean())})
    return pd.DataFrame(rows).sort_values(["macro_f1", "accuracy"], ascending=False).reset_index(drop=True)
