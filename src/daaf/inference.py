"""End-to-end DAAF inference shared by the notebooks and the Streamlit frontend.

``DAAFInference`` loads every artifact once (VADER + probability mapper,
fine-tuned DistilBERT, emoji lexicon/feature extractor/classifier, frozen
fuzzy + fusion configuration) and turns raw text into a validated
``InferenceResult``. No value is simulated: if an artifact is missing the
constructor raises a clear error instead of returning placeholder output.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from daaf.bert_branch import DistilBertPredictor
from daaf.config import BRANCHES, CLASS_NAMES, get_paths, load_config
from daaf.emoji_branch import EmojiSentimentModel
from daaf.fusion import DAAFFusion
from daaf.fuzzy_reliability import reliability_features
from daaf.preprocessing import prepare_text
from daaf.schemas import BranchResult, InferenceResult, probs_to_dict
from daaf.vader_branch import VaderEngine, VaderProbabilityMapper, vader_outputs

NO_EMOJI_MESSAGE = ("No usable emoji evidence detected. The emoji branch was excluded from DAAF "
                    "fusion for this input.")
UNRECOGNIZED_EMOJI_MESSAGE = ("Emojis were detected, but none is covered by the emoji sentiment lexicon. "
                              "The emoji branch was excluded from DAAF fusion for this input.")


class InputValidationError(ValueError):
    """User input that cannot be analysed (empty or too long)."""


@dataclass
class LoadReport:
    device: str
    seconds: float
    components: dict[str, float]


class DAAFInference:
    """Load all engines once; analyse single texts or batches."""

    def __init__(self, device: str | None = None):
        self.paths = get_paths()
        self.max_input_characters = int(load_config("project")["app"]["max_input_characters"])
        timings: dict[str, float] = {}
        t_all = time.perf_counter()

        t = time.perf_counter()
        self.vader = VaderEngine()
        self.vader_mapper = VaderProbabilityMapper.load(self.paths.models_vader)
        timings["vader"] = time.perf_counter() - t

        t = time.perf_counter()
        self.bert = DistilBertPredictor(device=device)
        timings["distilbert"] = time.perf_counter() - t

        t = time.perf_counter()
        self.emoji = EmojiSentimentModel.load(self.paths.models_emoji)
        timings["emoji"] = time.perf_counter() - t

        t = time.perf_counter()
        self.fusion = DAAFFusion.load_frozen(self.paths.models_fuzzy)
        timings["fusion"] = time.perf_counter() - t

        self.load_report = LoadReport(str(self.bert.device), time.perf_counter() - t_all, timings)

    # ------------------------------------------------------------------ #
    def validate_input(self, text: Any) -> str:
        if text is None or not str(text).strip():
            raise InputValidationError("Please enter some text to analyse.")
        text = str(text)
        if len(text) > self.max_input_characters:
            raise InputValidationError(
                f"The input is {len(text)} characters long; the maximum is {self.max_input_characters}.")
        return text

    def branch_frame(self, processed_texts: Sequence[str], sample_ids: Sequence[str] | None = None,
                     timings: dict[str, float] | None = None) -> pd.DataFrame:
        """Run the three engines and return the merged branch-output frame (one row per text)."""
        ids = list(sample_ids) if sample_ids is not None else [f"input_{i}" for i in range(len(processed_texts))]
        timings = timings if timings is not None else {}
        t = time.perf_counter()
        v = vader_outputs(self.vader, self.vader_mapper, processed_texts)
        timings["vader_ms"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        b = self.bert.predict(processed_texts, ids).drop(columns=["sample_id"])
        timings["distilbert_ms"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        e = self.emoji.predict(processed_texts)
        timings["emoji_ms"] = (time.perf_counter() - t) * 1000
        frame = pd.concat([pd.DataFrame({"sample_id": ids, "processed_text": list(processed_texts)}),
                           v.reset_index(drop=True), b.reset_index(drop=True), e.reset_index(drop=True)], axis=1)
        return frame

    def analyse_batch(self, texts: Sequence[str]) -> list[InferenceResult]:
        originals = [self.validate_input(t) for t in texts]
        processed = [prepare_text(t) for t in originals]
        if any(not p for p in processed):
            raise InputValidationError("The input contains no analysable text after cleaning.")
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        frame = self.branch_frame(processed, timings=timings)
        t = time.perf_counter()
        fused = self.fusion.fuse_frame(frame)
        timings["fusion_ms"] = (time.perf_counter() - t) * 1000
        timings["total_ms"] = (time.perf_counter() - t0) * 1000
        feats = reliability_features(frame)
        return [self._result(originals[i], frame.iloc[i], fused, feats, i, timings) for i in range(len(originals))]

    def analyse(self, text: str) -> InferenceResult:
        return self.analyse_batch([text])[0]

    # ------------------------------------------------------------------ #
    def _result(self, original: str, row: pd.Series, fused, feats, i: int,
                timings: dict[str, float]) -> InferenceResult:
        rel = {b: float(fused.reliability[i, j]) for j, b in enumerate(BRANCHES)}
        w = {b: float(fused.weights[i, j]) for j, b in enumerate(BRANCHES)}
        f = {b: {k: float(v[i]) for k, v in feats[b].items()} for b in BRANCHES}

        def probs(prefix: str) -> dict[str, float]:
            return probs_to_dict([float(row[f"{prefix}_probability_{c.lower()}"]) for c in CLASS_NAMES])

        vader = BranchResult(
            branch="vader", available=True,
            predicted_label=CLASS_NAMES[int(row["vader_predicted_label"])],
            probabilities=probs("vader"), confidence=float(row["vader_confidence"]),
            reliability=rel["vader"], weight=w["vader"], reliability_features=f["vader"],
            details={"raw_scores": {"positive": float(row["vader_positive"]), "negative": float(row["vader_negative"]),
                                    "neutral": float(row["vader_neutral"]), "compound": float(row["vader_compound"])},
                     "threshold_label": CLASS_NAMES[int(row["vader_threshold_label"])]})
        bert = BranchResult(
            branch="distilbert", available=True,
            predicted_label=CLASS_NAMES[int(row["bert_predicted_label"])],
            probabilities=probs("bert"), confidence=float(row["bert_confidence"]),
            reliability=rel["distilbert"], weight=w["distilbert"], reliability_features=f["distilbert"],
            details={"entropy": float(row["bert_entropy"]), "normalized_entropy": float(row["bert_normalized_entropy"]),
                     "margin": float(row["bert_margin"])})
        avail = bool(row["emoji_evidence_available"])
        status = str(row["evidence_status"])
        emoji_details = {
            "detected_emojis": row["emojis"].split() if row["emojis"] else [],
            "recognized_emojis": row["recognized"].split() if row["recognized"] else [],
            "unknown_emojis": row["unknown"].split() if row["unknown"] else [],
            "emoji_count": int(row["emoji_count"]), "unique_emoji_count": int(row["unique_emoji_count"]),
            "recognized_emoji_count": int(row["recognized_emoji_count"]),
            "unknown_emoji_count": int(row["unknown_emoji_count"]),
            "positive_emoji_score": float(row["positive_emoji_score"]),
            "negative_emoji_score": float(row["negative_emoji_score"]),
            "neutral_emoji_score": float(row["neutral_emoji_score"]),
            "positive_emoji_count": int(row["positive_emoji_count"]),
            "negative_emoji_count": int(row["negative_emoji_count"]),
            "neutral_emoji_count": int(row["neutral_emoji_count"]),
            "sentiment_balance": float(row["sentiment_balance"]),
            "sentiment_consistency": float(row["sentiment_consistency"]),
            "lexicon_coverage": float(row["lexicon_coverage"]),
            "evidence_status": status,
            "lexicon_entries": self._emoji_entries(row["emojis"]),
        }
        emoji = BranchResult(
            branch="emoji", available=avail,
            predicted_label=CLASS_NAMES[int(row["emoji_predicted_label"])] if avail else None,
            probabilities=probs("emoji") if avail else None,
            confidence=float(row["emoji_confidence"]) if avail else None,
            reliability=rel["emoji"], weight=w["emoji"],
            reliability_features=f["emoji"] if avail else {}, details=emoji_details,
            status_message="" if avail else (UNRECOGNIZED_EMOJI_MESSAGE if status == "unrecognized_only"
                                             else NO_EMOJI_MESSAGE))
        final_vec = fused.fused[i]
        return InferenceResult(
            original_text=original, processed_text=str(row["processed_text"]),
            final_sentiment=CLASS_NAMES[int(fused.predictions[i])],
            final_probabilities=probs_to_dict(final_vec),
            branches={"vader": vader, "distilbert": bert, "emoji": emoji},
            emoji_evidence_available=avail, fusion_method=str(self.fusion.fusion_config.get("method")),
            fallback_used=bool(fused.fallback[i]), timings_ms=dict(timings))

    def _emoji_entries(self, emojis: str) -> list[dict[str, Any]]:
        rows = []
        for tok in (emojis.split() if emojis else []):
            e = self.emoji.lexicon.lookup(tok)
            rows.append({"emoji": tok, "recognized": e is not None,
                         "p_negative": None if e is None else e.p_negative,
                         "p_neutral": None if e is None else e.p_neutral,
                         "p_positive": None if e is None else e.p_positive,
                         "score": None if e is None else e.score,
                         "polarity": None if e is None else self.emoji.lexicon.polarity(e.score)})
        return rows

    def explain_fuzzy(self, result: InferenceResult) -> dict[str, Any]:
        """Fuzzy-inference trace for each available branch (technical panel)."""
        out = {}
        for b, br in result.branches.items():
            if br.available:
                out[b] = self.fusion.reliability_system.explain(b, br.reliability_features)
        return out
