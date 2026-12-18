import unicodedata

from daaf.emoji_branch import extract_emojis
from daaf.preprocessing import clean_text, normalize_mentions, normalize_urls, prepare_text, preprocess_tweet


def test_url_normalization():
    assert normalize_urls("see https://t.co/abc123 now") == "see http now"
    assert normalize_urls("go to www.example.com/page.") == "go to http."
    assert preprocess_tweet("great!!! https://t.co/x😍") == "great!!! http😍"  # emoji glued to URL survives


def test_mention_normalization():
    assert normalize_mentions("@john_doe hi @Mary") == "@user hi @user"
    assert normalize_mentions("mail a@b.com") == "mail a@b.com"


def test_reference_example():
    assert preprocess_tweet("@john I LOVE this!!! 😍 https://t.co/xyz") == "@user I LOVE this!!! 😍 http"


def test_hashtag_punctuation_capitalization_preserved():
    text = "SO HAPPY!!! #Blessed #NoFilter :) sooooo good?!"
    assert prepare_text(text) == text


def test_emoji_preserved_and_sequences_intact():
    text = "family 👨‍👩‍👧 thumbs 👍🏽 heart ❤️ flag 🇮🇳 key 1️⃣"
    out = prepare_text(text)
    assert extract_emojis(out) == extract_emojis(text)
    assert "‍" in out and "️" in out and "\U0001F3FD" in out


def test_stray_zero_width_characters_removed():
    assert clean_text("hello​world‍ !﻿") == "helloworld !"


def test_html_entities_tags_and_escapes():
    assert clean_text("I &lt;3 this &amp; <b>that</b>") == "I <3 this & that"
    assert clean_text(r"don’t stop, ok \"yes\"") == "don’t stop, ok \"yes\""


def test_unicode_normalization_is_canonical_only():
    decomposed = "café"
    assert clean_text(decomposed) == unicodedata.normalize("NFC", decomposed)
    assert clean_text("ｆｕｌｌ") == "ｆｕｌｌ"  # NFKC would rewrite this; NFC keeps it


def test_whitespace_and_control_characters():
    assert clean_text("  a\tb\n\nc\x07  ") == "a b c"


def test_none_and_nan_inputs():
    assert preprocess_tweet(None) == "" and clean_text(float("nan")) == ""
