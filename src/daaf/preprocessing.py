"""Shared text preprocessing (Stage 1) and Unicode-safe cleaning (Stage 2).

The same functions are used by the notebooks, the inference module and the
Streamlit frontend, so training-time and serving-time text is identical.

Stage 1 (``preprocess_tweet``)
    * URLs      -> ``http``
    * @mentions -> ``@user``
    * everything else (case, emojis, hashtags, punctuation, elongations) is kept.

Stage 2 (``clean_text``)
    * decoding of literal ``\\uXXXX`` escapes and ``\\"`` left in the source text by an
      earlier export step (TweetEval train/validation contain ``\\u2019`` and ``\\u002c``)
    * HTML entity decoding (``&amp;`` -> ``&``), HTML tag removal
    * Unicode NFC normalisation (canonical only: NFKC would rewrite
      compatibility characters, so it is not used)
    * removal of invisible formatting characters and control characters, while
      keeping the zero-width joiner (ZWJ) inside emoji sequences, variation
      selectors, skin-tone modifiers and emoji tag sequences
    * whitespace normalisation
"""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterable

from daaf.config import load_config

ZWJ = "‍"
VS16 = "️"


@dataclass(frozen=True)
class PreprocessingConfig:
    url_pattern: str = r"(?:https?://|www\.)[A-Za-z0-9\-._~:/?\[\]@!$&'()*+,;=%]*[A-Za-z0-9/_\-=%~]"
    url_replacement: str = "http"
    mention_pattern: str = r"(?<![\w@])@\w+"
    mention_replacement: str = "@user"
    decode_literal_unicode_escapes: bool = True
    unescape_escaped_quotes: bool = True
    decode_html_entities: bool = True
    html_entity_decode_passes: int = 2
    remove_html_tags: bool = True
    html_tag_pattern: str = r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>"
    unicode_normalization_form: str | None = "NFC"
    remove_invisible_characters: bool = True
    preserve_emoji_zwj: bool = True
    remove_control_characters: bool = True
    normalize_whitespace: bool = True
    _compiled: dict = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def from_project(cls) -> "PreprocessingConfig":
        cfg = load_config("preprocessing")
        s1, s2 = cfg["stage_1"], cfg["stage_2"]
        return cls(
            url_pattern=s1["url_pattern"],
            url_replacement=s1["url_replacement"],
            mention_pattern=s1["mention_pattern"],
            mention_replacement=s1["mention_replacement"],
            decode_literal_unicode_escapes=s2.get("decode_literal_unicode_escapes", True),
            unescape_escaped_quotes=s2.get("unescape_escaped_quotes", True),
            decode_html_entities=s2["decode_html_entities"],
            html_entity_decode_passes=int(s2.get("html_entity_decode_passes", 1)),
            remove_html_tags=s2["remove_html_tags"],
            html_tag_pattern=s2["html_tag_pattern"],
            unicode_normalization_form=s2["unicode_normalization_form"],
            remove_invisible_characters=s2["remove_invisible_characters"],
            preserve_emoji_zwj=s2["preserve_emoji_zwj"],
            remove_control_characters=s2["remove_control_characters"],
            normalize_whitespace=s2["normalize_whitespace"],
        )

    def regex(self, name: str) -> re.Pattern:
        if name not in self._compiled:
            pattern = getattr(self, name)
            flags = re.IGNORECASE if name == "url_pattern" else 0
            self._compiled[name] = re.compile(pattern, flags)
        return self._compiled[name]


@lru_cache(maxsize=1)
def default_config() -> PreprocessingConfig:
    """Project preprocessing configuration (falls back to built-in defaults)."""
    try:
        return PreprocessingConfig.from_project()
    except FileNotFoundError:
        return PreprocessingConfig()


# --------------------------------------------------------------------------- #
# Stage 1
# --------------------------------------------------------------------------- #
def normalize_urls(text: str, config: PreprocessingConfig | None = None) -> str:
    cfg = config or default_config()
    return cfg.regex("url_pattern").sub(cfg.url_replacement, text)


def normalize_mentions(text: str, config: PreprocessingConfig | None = None) -> str:
    cfg = config or default_config()
    return cfg.regex("mention_pattern").sub(cfg.mention_replacement, text)


def preprocess_tweet(text: object, config: PreprocessingConfig | None = None) -> str:
    """Stage 1: normalise URLs and mentions; preserve every sentiment cue."""
    if text is None or (isinstance(text, float) and text != text):  # None / NaN
        return ""
    text = str(text)
    text = normalize_urls(text, config)
    text = normalize_mentions(text, config)
    return text


# --------------------------------------------------------------------------- #
# Stage 2
# --------------------------------------------------------------------------- #
# Format (Cf) characters that are safe to drop. ZWJ (U+200D) is handled
# separately; emoji tag characters (U+E0020-U+E007F) are kept for flag sequences.
_INVISIBLE_KEEP = {ZWJ}


def _is_emoji_component(ch: str) -> bool:
    """True for characters that may legitimately precede/follow a ZWJ in an emoji sequence."""
    cp = ord(ch)
    return (
        0x1F000 <= cp <= 0x1FAFF          # pictographs, emoticons, transport, supplemental symbols
        or 0x2600 <= cp <= 0x27BF         # misc symbols, dingbats (e.g. ❤, ♀, ♂, ⚕)
        or 0x2300 <= cp <= 0x23FF         # misc technical (e.g. ⌚)
        or 0x2B00 <= cp <= 0x2BFF         # arrows/symbols (e.g. ⭐, ⬛)
        or cp == 0xFE0F                   # variation selector-16
        or 0x1F3FB <= cp <= 0x1F3FF       # skin-tone modifiers
        or 0xE0020 <= cp <= 0xE007F       # tag characters
        or cp == 0x20E3                   # combining enclosing keycap
    )


def _strip_invisible(text: str, preserve_emoji_zwj: bool) -> str:
    out: list[str] = []
    n = len(text)
    for i, ch in enumerate(text):
        cat = unicodedata.category(ch)
        if ch == ZWJ:
            if preserve_emoji_zwj and 0 < i < n - 1 and _is_emoji_component(text[i - 1]) \
                    and _is_emoji_component(text[i + 1]):
                out.append(ch)
            continue
        if cat == "Cf" and ch not in _INVISIBLE_KEEP and not (0xE0020 <= ord(ch) <= 0xE007F):
            continue  # zero-width space, BOM, direction marks, soft hyphen, word joiner, ...
        out.append(ch)
    return "".join(out)


def _strip_control(text: str) -> str:
    # Cc = control characters. Tabs/newlines become spaces (later collapsed).
    return "".join(
        " " if ch in "\t\n\r\x0b\x0c" else ch
        for ch in text
        if unicodedata.category(ch) != "Cc" or ch in "\t\n\r\x0b\x0c"
    )


_WHITESPACE = re.compile(r"\s+")
_LITERAL_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")


def _decode_literal_escape(match: re.Match) -> str:
    ch = chr(int(match.group(1), 16))
    # Only printable, non-surrogate BMP characters are decoded; anything else is left untouched.
    if 0xD800 <= ord(ch) <= 0xDFFF or unicodedata.category(ch) in ("Cc", "Cs", "Cn"):
        return match.group(0)
    return ch


def decode_literal_escapes(text: str) -> str:
    """Turn literal ``\\u2019`` style escapes back into the character they encode."""
    return _LITERAL_ESCAPE.sub(_decode_literal_escape, text)


def clean_text(text: object, config: PreprocessingConfig | None = None) -> str:
    """Stage 2: Unicode-safe cleaning that preserves emojis, hashtags, case and punctuation."""
    cfg = config or default_config()
    if text is None or (isinstance(text, float) and text != text):
        return ""
    text = str(text)
    if cfg.decode_literal_unicode_escapes:
        text = decode_literal_escapes(text)
    if cfg.unescape_escaped_quotes:
        text = text.replace('\\"', '"')
    if cfg.decode_html_entities:
        for _ in range(max(1, cfg.html_entity_decode_passes)):
            decoded = html.unescape(text)
            if decoded == text:
                break
            text = decoded
    if cfg.remove_html_tags:
        text = cfg.regex("html_tag_pattern").sub(" ", text)
    if cfg.unicode_normalization_form:
        text = unicodedata.normalize(cfg.unicode_normalization_form, text)
    if cfg.remove_invisible_characters:
        text = _strip_invisible(text, cfg.preserve_emoji_zwj)
    if cfg.remove_control_characters:
        text = _strip_control(text)
    if cfg.normalize_whitespace:
        text = _WHITESPACE.sub(" ", text).strip()
    return text


def prepare_text(text: object, config: PreprocessingConfig | None = None) -> str:
    """Full serving-time pipeline: Stage 1 followed by Stage 2."""
    return clean_text(preprocess_tweet(text, config), config)


def prepare_texts(texts: Iterable[object], config: PreprocessingConfig | None = None) -> list[str]:
    return [prepare_text(t, config) for t in texts]


def describe_changes(before: str, after: str) -> list[str]:
    """Human-readable list of the transformation types applied (for reports)."""
    changes: list[str] = []
    if before == after:
        return changes
    cfg = default_config()
    if cfg.regex("url_pattern").search(before):
        changes.append("url_normalized")
    if cfg.regex("mention_pattern").search(before) and "@user" in after:
        changes.append("mention_normalized")
    if _LITERAL_ESCAPE.search(before) or '\\"' in before:
        changes.append("literal_escape_decoded")
    if html.unescape(before) != before:
        changes.append("html_entity_decoded")
    if cfg.regex("html_tag_pattern").search(before):
        changes.append("html_tag_removed")
    if any(unicodedata.category(c) in ("Cf", "Cc") for c in before):
        changes.append("invisible_or_control_removed")
    if _WHITESPACE.sub(" ", before).strip() != before:
        changes.append("whitespace_normalized")
    if unicodedata.normalize("NFC", before) != before:
        changes.append("unicode_normalized")
    return changes or ["other"]
