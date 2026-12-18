"""Evaluation metrics: classification scores, confusion matrices, calibration."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from daaf.config import CLASS_NAMES

LABELS = list(range(len(CLASS_NAMES)))


def classification_metrics(y_true, y_pred) -> dict[str, Any]:
    """Accuracy, macro/weighted scores and per-class precision/recall/F1."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if len(y_true) == 0:
        return {"n": 0}
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    out: dict[str, Any] = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)),
    }
    for i, name in enumerate(CLASS_NAMES):
        key = name.lower()
        out[f"{key}_precision"] = float(p[i])
        out[f"{key}_recall"] = float(r[i])
        out[f"{key}_f1"] = float(f[i])
        out[f"{key}_support"] = int(s[i])
    return out


def metrics_table(results: dict[str, tuple]) -> pd.DataFrame:
    """``{system: (y_true, y_pred)}`` -> one-row-per-system metrics DataFrame."""
    rows = []
    for name, (yt, yp) in results.items():
        rows.append({"system": name, **classification_metrics(yt, yp)})
    return pd.DataFrame(rows)


def confusion(y_true, y_pred, normalize: str | None = None) -> pd.DataFrame:
    cm = confusion_matrix(np.asarray(y_true, int), np.asarray(y_pred, int), labels=LABELS, normalize=normalize)
    return pd.DataFrame(cm, index=[f"true_{c}" for c in CLASS_NAMES], columns=[f"pred_{c}" for c in CLASS_NAMES])


def brier_score(y_true, probs) -> float:
    """Multi-class Brier score: mean squared error against one-hot targets (lower is better)."""
    probs = np.asarray(probs, float)
    onehot = np.eye(probs.shape[1])[np.asarray(y_true, int)]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def log_loss_safe(y_true, probs, eps: float = 1e-12) -> float:
    probs = np.clip(np.asarray(probs, float), eps, 1.0)
    return float(-np.mean(np.log(probs[np.arange(len(probs)), np.asarray(y_true, int)])))


def reliability_bins(y_true, probs, n_bins: int = 10) -> pd.DataFrame:
    """Top-label calibration bins (confidence vs. accuracy)."""
    probs = np.asarray(probs, float)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == np.asarray(y_true, int)).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = idx == b
        rows.append({
            "bin": b, "lower": edges[b], "upper": edges[b + 1], "count": int(mask.sum()),
            "mean_confidence": float(conf[mask].mean()) if mask.any() else np.nan,
            "accuracy": float(correct[mask].mean()) if mask.any() else np.nan,
        })
    return pd.DataFrame(rows)


def expected_calibration_error(y_true, probs, n_bins: int = 10) -> float:
    bins = reliability_bins(y_true, probs, n_bins)
    n = bins["count"].sum()
    if n == 0:
        return float("nan")
    valid = bins["count"] > 0
    gaps = (bins.loc[valid, "accuracy"] - bins.loc[valid, "mean_confidence"]).abs()
    return float((gaps * bins.loc[valid, "count"]).sum() / n)


def calibration_summary(y_true, probs, n_bins: int = 10) -> dict[str, float]:
    return {
        "brier_score": brier_score(y_true, probs),
        "ece": expected_calibration_error(y_true, probs, n_bins),
        "log_loss": log_loss_safe(y_true, probs),
        "mean_confidence": float(np.asarray(probs).max(axis=1).mean()),
    }


def plot_confusion_matrix(cm: pd.DataFrame, title: str, ax=None, normalize: bool = False):
    import matplotlib.pyplot as plt
    import seaborn as sns

    if ax is None:
        _, ax = plt.subplots(figsize=(4.6, 3.8))
    sns.heatmap(cm.values, annot=True, fmt=".2f" if normalize else "d", cmap="Blues", cbar=False,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted sentiment")
    ax.set_ylabel("True sentiment")
    return ax
