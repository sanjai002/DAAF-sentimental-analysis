"""Engine A - VADER lexicon-based sentiment.

* ``VaderEngine`` wraps NLTK's ``SentimentIntensityAnalyzer`` and returns the
  raw ``pos/neg/neu/compound`` scores plus the standard threshold label
  (compound >= 0.05 Positive, <= -0.05 Negative, otherwise Neutral).
* ``VaderProbabilityMapper`` turns the raw scores - which are *not*
  probabilities - into calibrated three-class probabilities with a
  multinomial logistic regression fitted on the training split only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from daaf.config import CLASS_NAMES, NUM_CLASSES, get_paths, load_config
from daaf.utils import get_logger, save_json

LOGGER = get_logger("daaf.vader")

RAW_COLUMNS = ["vader_positive", "vader_negative", "vader_neutral", "vader_compound"]
PROB_COLUMNS = ["vader_probability_negative", "vader_probability_neutral", "vader_probability_positive"]


def ensure_vader_lexicon(nltk_dir: Path | None = None) -> Path:
    """Make the NLTK VADER lexicon available from the project-local NLTK directory."""
    import nltk

    nltk_dir = nltk_dir or get_paths().nltk_data
    nltk_dir.mkdir(parents=True, exist_ok=True)
    if str(nltk_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(nltk_dir))
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        LOGGER.info("Downloading NLTK vader_lexicon to %s", nltk_dir)
        if not nltk.download("vader_lexicon", download_dir=str(nltk_dir), quiet=True):
            raise RuntimeError("Could not download the NLTK VADER lexicon (network required once).")
    return nltk_dir


class VaderEngine:
    """Thin, reusable wrapper around NLTK VADER."""

    def __init__(self, positive_threshold: float | None = None, negative_threshold: float | None = None):
        cfg = load_config("model")["vader"]
        self.positive_threshold = cfg["positive_threshold"] if positive_threshold is None else positive_threshold
        self.negative_threshold = cfg["negative_threshold"] if negative_threshold is None else negative_threshold
        ensure_vader_lexicon()
        from nltk.sentiment.vader import SentimentIntensityAnalyzer

        self._analyzer = SentimentIntensityAnalyzer()

    def score(self, text: str) -> dict[str, float]:
        s = self._analyzer.polarity_scores(text or "")
        return {"vader_positive": s["pos"], "vader_negative": s["neg"],
                "vader_neutral": s["neu"], "vader_compound": s["compound"]}

    def score_many(self, texts: Iterable[str]) -> pd.DataFrame:
        return pd.DataFrame([self.score(t) for t in texts], columns=RAW_COLUMNS)

    def threshold_label(self, compound) -> np.ndarray:
        """Baseline compound-threshold class ids (0=Negative, 1=Neutral, 2=Positive)."""
        c = np.asarray(compound, dtype=float)
        return np.where(c >= self.positive_threshold, 2, np.where(c <= self.negative_threshold, 0, 1))


def mapper_features(raw: pd.DataFrame) -> np.ndarray:
    """Feature matrix used by the probability mapper (derived only from raw VADER scores)."""
    c = raw["vader_compound"].to_numpy(float)
    return np.column_stack([
        raw["vader_positive"].to_numpy(float),
        raw["vader_negative"].to_numpy(float),
        raw["vader_neutral"].to_numpy(float),
        c, np.abs(c), c ** 2,
    ])


class VaderProbabilityMapper:
    """Train-fitted multinomial logistic regression: raw VADER scores -> class probabilities."""

    FILE_NAME = "vader_probability_mapper.joblib"

    def __init__(self, C: float = 1.0, max_iter: int = 2000, class_weight=None, random_state: int = 42):
        self.pipeline = Pipeline([
            ("scale", StandardScaler()),
            ("logreg", LogisticRegression(C=C, max_iter=max_iter, class_weight=class_weight,
                                          random_state=random_state)),
        ])
        self.fitted = False

    @classmethod
    def from_config(cls, seed: int = 42) -> "VaderProbabilityMapper":
        cfg = load_config("model")["vader"]["probability_mapper"]
        return cls(C=cfg["C"], max_iter=cfg["max_iter"], class_weight=cfg["class_weight"], random_state=seed)

    def fit(self, raw_train: pd.DataFrame, labels: Sequence[int]) -> "VaderProbabilityMapper":
        self.pipeline.fit(mapper_features(raw_train), np.asarray(labels, int))
        classes = list(self.pipeline.named_steps["logreg"].classes_)
        if classes != list(range(NUM_CLASSES)):
            raise ValueError(f"Mapper was not fitted on all three classes: {classes}")
        self.fitted = True
        return self

    def predict_proba(self, raw: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("VaderProbabilityMapper is not fitted")
        return self.pipeline.predict_proba(mapper_features(raw))

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / self.FILE_NAME
        joblib.dump(self.pipeline, path)
        lr = self.pipeline.named_steps["logreg"]
        save_json({
            "type": "StandardScaler + multinomial LogisticRegression",
            "features": load_config("model")["vader"]["probability_mapper"]["features"],
            "classes": list(CLASS_NAMES),
            "coefficients": lr.coef_.tolist(),
            "intercepts": lr.intercept_.tolist(),
            "fitted_on": "train split only",
        }, directory / "vader_probability_mapper_info.json")
        return path

    @classmethod
    def load(cls, directory: Path | None = None) -> "VaderProbabilityMapper":
        directory = directory or get_paths().models_vader
        path = directory / cls.FILE_NAME
        if not path.is_file():
            raise FileNotFoundError(f"VADER probability mapper not found at {path}. Run Stage 4.")
        obj = cls()
        obj.pipeline = joblib.load(path)
        obj.fitted = True
        return obj


def vader_outputs(engine: VaderEngine, mapper: VaderProbabilityMapper, texts: Sequence[str]) -> pd.DataFrame:
    """Full branch output: raw scores, threshold label, mapped probabilities and confidence."""
    raw = engine.score_many(texts)
    probs = mapper.predict_proba(raw)
    out = raw.copy()
    out["vader_threshold_label"] = engine.threshold_label(raw["vader_compound"])
    for i, col in enumerate(PROB_COLUMNS):
        out[col] = probs[:, i]
    out["vader_predicted_label"] = probs.argmax(axis=1)
    out["vader_confidence"] = probs.max(axis=1)
    return out
