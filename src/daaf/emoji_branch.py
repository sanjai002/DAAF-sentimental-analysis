"""Engine C - emoji sentiment analysis (independent of VADER).

Resource: Emoji Sentiment Ranking v1.0 (Kralj Novak et al., 2015, CC BY-SA 4.0).
Each lexicon row gives the number of tweets containing the emoji that human
annotators labelled negative / neutral / positive. Following the original
paper, class probabilities are Laplace-smoothed:

    p_c = (N_c + 1) / (N + 3),     sentiment score s = p_pos - p_neg

Pipeline
    1. ``extract_emojis``      - Unicode-aware extraction (``emoji`` library) of full
                                 emoji sequences (ZWJ, skin tones, flags, keycaps), plus
                                 single lexicon symbols the library does not treat as emoji.
    2. ``EmojiLexicon.lookup`` - exact -> canonical (variation selector / skin tone removed)
                                 -> ZWJ-component fallback.
    3. ``compute_evidence``    - counts, repetition, coverage, polarity evidence, balance,
                                 consistency, availability status.
    4. ``EmojiFeatureExtractor`` - sparse identity + adjacent-pair features (fitted on train)
                                 + scaled lexicon-derived numeric features.
    5. ``EmojiSentimentModel``  - classifier trained only on samples with usable evidence.

A text without recognised emojis gets ``emoji_evidence_available = False`` and
no probabilities: the branch is excluded from fusion rather than treated as neutral.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import emoji as emoji_lib
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import StandardScaler

from daaf.config import CLASS_NAMES, get_paths, load_config
from daaf.utils import get_logger, save_json

LOGGER = get_logger("daaf.emoji")

ZWJ = "‍"
_STRIP_CHARS = {"️", "︎"} | {chr(c) for c in range(0x1F3FB, 0x1F400)}
PROB_COLUMNS = ["emoji_probability_negative", "emoji_probability_neutral", "emoji_probability_positive"]

STATUS_AVAILABLE = "available"
STATUS_NO_EMOJI = "no_emoji"
STATUS_UNRECOGNIZED = "unrecognized_only"


def canonical_emoji(token: str) -> str:
    """Remove variation selectors and skin-tone modifiers (keeps ZWJ structure)."""
    return "".join(ch for ch in token if ch not in _STRIP_CHARS)


# --------------------------------------------------------------------------- #
# Lexicon
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LexiconEntry:
    key: str
    p_negative: float
    p_neutral: float
    p_positive: float
    score: float
    occurrences: int
    match_type: str  # exact | canonical | zwj_components


class EmojiLexicon:
    """Emoji Sentiment Ranking lexicon with smoothed class probabilities."""

    def __init__(self, table: pd.DataFrame, smoothing: float = 1.0, min_occurrences: int = 1,
                 positive_threshold: float = 0.1, negative_threshold: float = -0.1):
        self.smoothing = smoothing
        self.positive_threshold = positive_threshold
        self.negative_threshold = negative_threshold
        t = table[table["Occurrences"] >= min_occurrences].copy()
        n = t["Negative"] + t["Neutral"] + t["Positive"]
        denom = n + 3 * smoothing
        t["p_negative"] = (t["Negative"] + smoothing) / denom
        t["p_neutral"] = (t["Neutral"] + smoothing) / denom
        t["p_positive"] = (t["Positive"] + smoothing) / denom
        t["sentiment_score"] = t["p_positive"] - t["p_negative"]
        t["key"] = t["Emoji"].map(canonical_emoji)
        t = t.drop_duplicates("key", keep="first")
        self.table = t.reset_index(drop=True)
        self._entries: dict[str, tuple[float, float, float, float, int]] = {
            r.key: (r.p_negative, r.p_neutral, r.p_positive, r.sentiment_score, int(r.Occurrences))
            for r in self.table.itertuples()
        }
        self.symbols: frozenset[str] = frozenset(k for k in self._entries if len(k) == 1)

    @classmethod
    def from_project(cls) -> "EmojiLexicon":
        cfg = load_config("emoji")
        path = get_paths().emoji_resource_dir / cfg["resource"]["file"]
        if not path.is_file():
            raise FileNotFoundError(f"Emoji Sentiment Ranking file not found: {path}. See docs/INSTALLATION.md.")
        lex = cfg["lexicon"]
        return cls(pd.read_csv(path, encoding="utf-8"), lex["laplace_smoothing"], lex["min_occurrences"],
                   lex["positive_score_threshold"], lex["negative_score_threshold"])

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, token: str) -> bool:
        return self.lookup(token) is not None

    def polarity(self, score: float) -> str:
        if score > self.positive_threshold:
            return "positive"
        if score < self.negative_threshold:
            return "negative"
        return "neutral"

    def lookup(self, token: str) -> LexiconEntry | None:
        if token in self._entries:
            return LexiconEntry(token, *self._entries[token], "exact")
        canon = canonical_emoji(token)
        if canon in self._entries:
            return LexiconEntry(canon, *self._entries[canon], "canonical")
        if ZWJ in canon:
            parts = [self._entries[p] for p in canon.split(ZWJ) if p in self._entries]
            if parts:
                arr = np.array([p[:4] for p in parts], float).mean(axis=0)
                return LexiconEntry(canon, float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]),
                                    int(min(p[4] for p in parts)), "zwj_components")
        return None


# --------------------------------------------------------------------------- #
# Extraction and evidence
# --------------------------------------------------------------------------- #
def extract_emojis(text: str, lexicon: EmojiLexicon | None = None) -> list[str]:
    """Emoji tokens in order of appearance (full sequences kept intact)."""
    if not text:
        return []
    found = [(m["match_start"], m["match_end"], m["emoji"]) for m in emoji_lib.emoji_list(text)]
    if lexicon is not None:
        covered = np.zeros(len(text), bool)
        for s, e, _ in found:
            covered[s:e] = True
        for i, ch in enumerate(text):
            if not covered[i] and ch in lexicon.symbols:
                found.append((i, i + 1, ch))
    found.sort(key=lambda x: x[0])
    return [tok for _, _, tok in found]


@dataclass
class EmojiEvidence:
    emojis: list[str] = field(default_factory=list)
    emoji_count: int = 0
    unique_emoji_count: int = 0
    repeated_emoji_count: int = 0
    max_repetition: int = 0
    recognized_emoji_count: int = 0
    unknown_emoji_count: int = 0
    unknown_emoji_ratio: float = 0.0
    lexicon_coverage: float = 0.0
    positive_emoji_score: float = 0.0
    negative_emoji_score: float = 0.0
    neutral_emoji_score: float = 0.0
    sentiment_balance: float = 0.0
    positive_emoji_count: int = 0
    negative_emoji_count: int = 0
    neutral_emoji_count: int = 0
    sentiment_consistency: float = 0.0
    emoji_evidence_available: bool = False
    evidence_status: str = STATUS_NO_EMOJI
    recognized: list[dict[str, Any]] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)

    def as_row(self) -> dict[str, Any]:
        d = asdict(self)
        d["emojis"] = " ".join(self.emojis)
        d["recognized"] = " ".join(r["emoji"] for r in self.recognized)
        d["unknown"] = " ".join(self.unknown)
        return d


NUMERIC_EVIDENCE_COLUMNS = [
    "emoji_count", "unique_emoji_count", "repeated_emoji_count", "max_repetition", "recognized_emoji_count",
    "unknown_emoji_count", "unknown_emoji_ratio", "lexicon_coverage", "positive_emoji_score",
    "negative_emoji_score", "neutral_emoji_score", "sentiment_balance", "positive_emoji_count",
    "negative_emoji_count", "neutral_emoji_count", "sentiment_consistency",
]


def compute_evidence(text: str, lexicon: EmojiLexicon) -> EmojiEvidence:
    tokens = extract_emojis(text, lexicon)
    ev = EmojiEvidence(emojis=tokens)
    if not tokens:
        return ev
    counts = Counter(canonical_emoji(t) for t in tokens)
    ev.emoji_count = len(tokens)
    ev.unique_emoji_count = len(counts)
    ev.repeated_emoji_count = ev.emoji_count - ev.unique_emoji_count
    ev.max_repetition = max(counts.values())
    pos_p, neg_p, neu_p, scores = [], [], [], []
    for tok in tokens:
        entry = lexicon.lookup(tok)
        if entry is None:
            ev.unknown.append(tok)
            continue
        pol = lexicon.polarity(entry.score)
        ev.recognized.append({"emoji": tok, "key": entry.key, "p_negative": entry.p_negative,
                              "p_neutral": entry.p_neutral, "p_positive": entry.p_positive,
                              "score": entry.score, "polarity": pol, "match_type": entry.match_type,
                              "lexicon_occurrences": entry.occurrences})
        pos_p.append(entry.p_positive); neg_p.append(entry.p_negative)
        neu_p.append(entry.p_neutral); scores.append(entry.score)
        setattr(ev, f"{pol}_emoji_count", getattr(ev, f"{pol}_emoji_count") + 1)
    ev.recognized_emoji_count = len(ev.recognized)
    ev.unknown_emoji_count = len(ev.unknown)
    ev.unknown_emoji_ratio = ev.unknown_emoji_count / ev.emoji_count
    ev.lexicon_coverage = ev.recognized_emoji_count / ev.emoji_count
    if ev.recognized_emoji_count:
        ev.positive_emoji_score = float(np.mean(pos_p))
        ev.negative_emoji_score = float(np.mean(neg_p))
        ev.neutral_emoji_score = float(np.mean(neu_p))
        ev.sentiment_balance = float(np.mean(scores))
        ev.sentiment_consistency = max(ev.positive_emoji_count, ev.negative_emoji_count,
                                       ev.neutral_emoji_count) / ev.recognized_emoji_count
        ev.emoji_evidence_available = True
        ev.evidence_status = STATUS_AVAILABLE
    else:
        ev.evidence_status = STATUS_UNRECOGNIZED
    return ev


def evidence_frame(texts: Sequence[str], lexicon: EmojiLexicon, sample_ids: Sequence[str] | None = None) -> pd.DataFrame:
    rows = [compute_evidence(t, lexicon).as_row() for t in texts]
    frame = pd.DataFrame(rows)
    if sample_ids is not None:
        frame.insert(0, "sample_id", list(sample_ids))
    return frame


def lexicon_training_frame(lexicon: EmojiLexicon) -> pd.DataFrame:
    """Training data for the emoji classifier built from the resource's human annotations.

    TweetEval's train/validation splits contain no emoji characters at all, so the
    emoji engine is trained on the Emoji Sentiment Ranking annotations instead: for
    every emoji ``e`` and class ``c`` with ``N_c(e) > 0`` one row is created whose
    text is the emoji, label is ``c`` and ``sample_weight`` is ``N_c(e)`` (the number of
    human-annotated tweets containing ``e`` that were labelled ``c``). Features are
    computed with the same ``compute_evidence`` used at inference time.
    """
    rows = []
    for r in lexicon.table.itertuples():
        ev = compute_evidence(r.Emoji, lexicon).as_row()
        for label, count in ((0, r.Negative), (1, r.Neutral), (2, r.Positive)):
            if count > 0:
                rows.append({"sample_id": f"esr_{ord(r.Emoji[0]):X}_{label}", "label": label,
                             "sample_weight": float(count), "emoji_group": r.key, **ev})
    frame = pd.DataFrame(rows)
    return frame[frame["emoji_evidence_available"]].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Feature representation
# --------------------------------------------------------------------------- #
def _identity_tokens(emojis: str | list[str], use_pairs: bool) -> list[str]:
    toks = emojis.split() if isinstance(emojis, str) else list(emojis)
    canon = [canonical_emoji(t) for t in toks]
    out = [f"E:{c}" for c in canon]
    if use_pairs:
        out += [f"P:{a}|{b}" for a, b in zip(canon, canon[1:])]
    return out


def _whitespace_analyzer(doc: str) -> list[str]:
    return doc.split(" ") if doc else []


class EmojiFeatureExtractor:
    """Sparse emoji identity/combination counts + scaled lexicon-derived numeric features.

    ``fit`` must only be called on training data.
    """

    def __init__(self, min_df: int = 2, use_pairs: bool = True, count_cap: int = 10):
        self.min_df = min_df
        self.use_pairs = use_pairs
        self.count_cap = count_cap
        self.vectorizer = CountVectorizer(analyzer=_whitespace_analyzer, min_df=min_df, lowercase=False)
        self.scaler = StandardScaler()
        self.fitted = False

    @classmethod
    def from_config(cls) -> "EmojiFeatureExtractor":
        f = load_config("emoji")["features"]
        return cls(f["identity_min_df"], f["use_adjacent_pair_features"], f["count_cap"])

    def _docs(self, evidence: pd.DataFrame) -> list[str]:
        return [" ".join(_identity_tokens(e, self.use_pairs)) for e in evidence["emojis"].fillna("")]

    def _numeric(self, evidence: pd.DataFrame) -> np.ndarray:
        x = evidence[NUMERIC_EVIDENCE_COLUMNS].to_numpy(float)
        count_like = [NUMERIC_EVIDENCE_COLUMNS.index(c) for c in (
            "emoji_count", "unique_emoji_count", "repeated_emoji_count", "max_repetition",
            "recognized_emoji_count", "unknown_emoji_count", "positive_emoji_count",
            "negative_emoji_count", "neutral_emoji_count")]
        x[:, count_like] = np.log1p(np.minimum(x[:, count_like], self.count_cap))
        return x

    def fit(self, evidence_train: pd.DataFrame) -> "EmojiFeatureExtractor":
        self.vectorizer.fit(self._docs(evidence_train))
        self.scaler.fit(self._numeric(evidence_train))
        self.fitted = True
        return self

    def transform(self, evidence: pd.DataFrame) -> sparse.csr_matrix:
        if not self.fitted:
            raise RuntimeError("EmojiFeatureExtractor must be fitted on training data first")
        ident = self.vectorizer.transform(self._docs(evidence)).astype(float)
        ident.data = np.log1p(np.minimum(ident.data, self.count_cap))
        num = sparse.csr_matrix(self.scaler.transform(self._numeric(evidence)))
        return sparse.hstack([ident, num], format="csr")

    @property
    def feature_names(self) -> list[str]:
        return list(self.vectorizer.get_feature_names_out()) + [f"num:{c}" for c in NUMERIC_EVIDENCE_COLUMNS]


# --------------------------------------------------------------------------- #
# Complete emoji engine
# --------------------------------------------------------------------------- #
class EmojiSentimentModel:
    """Lexicon + fitted feature extractor + fitted classifier."""

    EXTRACTOR_FILE = "emoji_feature_extractor.joblib"
    CLASSIFIER_FILE = "emoji_classifier.joblib"

    def __init__(self, lexicon: EmojiLexicon, extractor: EmojiFeatureExtractor, classifier: Any | None = None):
        self.lexicon = lexicon
        self.extractor = extractor
        self.classifier = classifier

    def save_extractor(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        return Path(joblib.dump(self.extractor, directory / self.EXTRACTOR_FILE)[0])

    def save_classifier(self, directory: Path, metadata: dict[str, Any] | None = None) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = Path(joblib.dump(self.classifier, directory / self.CLASSIFIER_FILE)[0])
        if metadata:
            save_json(metadata, directory / "emoji_model_info.json")
        return path

    @classmethod
    def load(cls, directory: Path | None = None, require_classifier: bool = True) -> "EmojiSentimentModel":
        directory = directory or get_paths().models_emoji
        ext_path, clf_path = directory / cls.EXTRACTOR_FILE, directory / cls.CLASSIFIER_FILE
        if not ext_path.is_file():
            raise FileNotFoundError(f"Emoji feature extractor not found at {ext_path}. Run Stage 3.")
        classifier = None
        if clf_path.is_file():
            classifier = joblib.load(clf_path)
        elif require_classifier:
            raise FileNotFoundError(f"Emoji classifier not found at {clf_path}. Run Stage 4.")
        return cls(EmojiLexicon.from_project(), joblib.load(ext_path), classifier)

    def evidence(self, texts: Sequence[str], sample_ids: Sequence[str] | None = None) -> pd.DataFrame:
        return evidence_frame(texts, self.lexicon, sample_ids)

    def predict_from_evidence(self, evidence: pd.DataFrame) -> pd.DataFrame:
        """Add probabilities/labels; rows without usable evidence get NaN (not a fake prediction)."""
        if self.classifier is None:
            raise RuntimeError("Emoji classifier is not loaded")
        out = evidence.copy()
        avail = out["emoji_evidence_available"].astype(bool).to_numpy()
        probs = np.full((len(out), len(CLASS_NAMES)), np.nan)
        if avail.any():
            p = self.classifier.predict_proba(self.extractor.transform(out.loc[avail]))
            full = np.zeros((p.shape[0], len(CLASS_NAMES)))
            full[:, list(self.classifier.classes_)] = p
            probs[avail] = full
        for i, col in enumerate(PROB_COLUMNS):
            out[col] = probs[:, i]
        pred = np.where(avail, np.nan_to_num(probs, nan=-1).argmax(axis=1), -1)
        out["emoji_predicted_label"] = pred.astype(int)  # -1 = unavailable
        out["emoji_confidence"] = np.where(avail, np.nan_to_num(probs, nan=0).max(axis=1), np.nan)
        return out

    def predict(self, texts: Sequence[str], sample_ids: Sequence[str] | None = None) -> pd.DataFrame:
        return self.predict_from_evidence(self.evidence(texts, sample_ids))
