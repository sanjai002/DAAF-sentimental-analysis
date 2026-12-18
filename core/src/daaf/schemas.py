"""Typed response structures for the inference pipeline.

Every numeric value in these objects is produced by the real pipeline; the
classes only validate and serialise. A branch that did not produce a
prediction (e.g. the emoji branch without usable emoji evidence) has
``available=False`` and ``probabilities=None`` - never a fabricated vector.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from daaf.config import BRANCHES, CLASS_NAMES

_PROB_TOL = 1e-4


def _check_probabilities(probs: dict[str, float] | None, owner: str) -> None:
    if probs is None:
        return
    keys = [c.lower() for c in CLASS_NAMES]
    if list(probs) != keys:
        raise ValueError(f"{owner}: probability keys must be {keys} in that order, got {list(probs)}")
    vals = list(probs.values())
    if not all(isinstance(v, float) and math.isfinite(v) and v >= -1e-12 for v in vals):
        raise ValueError(f"{owner}: probabilities must be finite and non-negative: {vals}")
    if abs(sum(vals) - 1.0) > _PROB_TOL:
        raise ValueError(f"{owner}: probabilities must sum to 1 (got {sum(vals):.6f})")


def _check_unit(value: float | None, owner: str) -> None:
    if value is None:
        return
    if not (isinstance(value, float) and math.isfinite(value) and -1e-9 <= value <= 1 + 1e-9):
        raise ValueError(f"{owner}: value must lie in [0, 1], got {value}")


def probs_to_dict(vector) -> dict[str, float]:
    return {c.lower(): float(v) for c, v in zip(CLASS_NAMES, vector)}


@dataclass
class BranchResult:
    """Common branch output (shared fields)."""

    branch: str
    available: bool
    predicted_label: Optional[str]
    probabilities: Optional[dict[str, float]]
    confidence: Optional[float]
    reliability: float
    weight: float
    reliability_features: dict[str, float] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)
    status_message: str = ""

    def __post_init__(self) -> None:
        if self.branch not in BRANCHES:
            raise ValueError(f"Unknown branch {self.branch!r}")
        _check_probabilities(self.probabilities, self.branch)
        _check_unit(self.reliability, f"{self.branch}.reliability")
        _check_unit(self.weight, f"{self.branch}.weight")
        if self.available:
            if self.probabilities is None or self.predicted_label not in CLASS_NAMES:
                raise ValueError(f"{self.branch}: available branch requires probabilities and a label")
        else:
            if self.probabilities is not None or self.predicted_label is not None:
                raise ValueError(f"{self.branch}: unavailable branch must not carry a prediction")
            if self.weight != 0.0:
                raise ValueError(f"{self.branch}: unavailable branch must have zero weight")


@dataclass
class InferenceResult:
    original_text: str
    processed_text: str
    final_sentiment: str
    final_probabilities: dict[str, float]
    branches: dict[str, BranchResult]
    emoji_evidence_available: bool
    fusion_method: str
    fallback_used: bool
    timings_ms: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.final_sentiment not in CLASS_NAMES:
            raise ValueError(f"Invalid final sentiment {self.final_sentiment!r}")
        _check_probabilities(self.final_probabilities, "final")
        if set(self.branches) != set(BRANCHES):
            raise ValueError(f"branches must contain exactly {BRANCHES}")
        total = sum(b.weight for b in self.branches.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"dynamic weights must sum to 1, got {total}")

    @property
    def reliability(self) -> dict[str, float]:
        return {k: b.reliability for k, b in self.branches.items()}

    @property
    def dynamic_weights(self) -> dict[str, float]:
        return {k: b.weight for k, b in self.branches.items()}

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["reliability"] = self.reliability
        d["dynamic_weights"] = self.dynamic_weights
        return d
