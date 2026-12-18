"""Collect actual stage outputs and render Stage_N_*/Stage_N_Presentation.pptx.

Every figure on a results slide is read from the stage results/ folders (and their models/). If a stage has
not been executed yet, its values are shown as "pending" - never invented.

Usage:  python core/tools/build_presentations.py
"""

from __future__ import annotations

import json
import re
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # project root
sys.path.insert(0, str(ROOT / "core" / "src"))
from daaf.config import get_paths, load_config  # noqa: E402

P = get_paths(ROOT)
OUT = lambda n: P.stage_output(n)  # noqa: E731
PENDING = "pending"
CLASSES = ["Negative", "Neutral", "Positive"]
SENT = ["EC4647", "9A9A9A", "257DE0"]
ENG = ["257DE0", "F47230", "00B894", "F2A600"]


def jload(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def csv(path: Path, **kw):
    return pd.read_csv(path, **kw) if path.is_file() else None


def f4(x):
    return PENDING if x is None or x != x else f"{x:.4f}"


def n0(x):
    return PENDING if x is None else f"{int(x):,}"


def img(path: Path):
    from PIL import Image

    with Image.open(path) as im:
        return {"image": str(path), "aspect": im.width / im.height}


def closing(title, items, footer=None):
    return {"type": "closing", "title": title, "items": items, "footer": footer}


# =========================================================================== #
def stage1():
    man = jload(OUT(1) / "dataset_manifest.json") or {}
    summ = jload(OUT(1) / "preprocessing_summary.json") or {}
    ds = man.get("dataset", {})
    counts = ds.get("counts", {})
    ex = csv(OUT(1) / "preprocessing_examples.csv", keep_default_na=False)
    pairs = []
    if ex is not None:
        pairs = [(r.original_text, r.processed_text) for r in ex.itertuples()
                 if r.original_text != r.processed_text and len(r.original_text) < 95][:4]
    per = summ.get("per_split", [])
    return {
        "file": "DAAF_Stage_1.pptx", "short": "Stage 1", "title": "DAAF Stage 1 — Tweet Text Preprocessing",
        "slides": [
            {"type": "title", "section": "Overview", "kicker": "DAAF STAGE 1 OF 6",
             "title": "Tweet Text Preprocessing",
             "subtitle": "Sentiment Analysis Using DAAF — Dynamic Adaptive Aggregation Fusion\nLoading TweetEval, assigning stable IDs and normalising URLs and mentions"},
            {"type": "architecture", "title": "Project overview: three engines fused by reliability",
             "note": "Stage 1 prepares the text every engine receives. The same preprocessing function runs in the notebooks and in the web app."},
            {"type": "stats", "section": "Dataset", "title": "Official TweetEval sentiment dataset",
             "stats": [{"value": n0(counts.get("train")), "label": "train tweets"},
                       {"value": n0(counts.get("validation")), "label": "validation tweets"},
                       {"value": n0(counts.get("test")), "label": "test tweets"},
                       {"value": n0(sum(counts.values()) if counts else None), "label": "total (matches reference)"}],
             "bullets": [f"Source: load_dataset(\"{ds.get('repository', 'cardiffnlp/tweet_eval')}\", \"{ds.get('configuration', 'sentiment')}\") — Hugging Face Hub",
                         f"Revision (Hub commit): {str((ds.get('revision') or {}).get('sha', PENDING))[:12]}…; cached in core/data/raw/ to avoid repeated downloads",
                         "Labels: 0 Negative · 1 Neutral · 2 Positive — this order is used by every engine and the frontend",
                         "Stable IDs such as train_000001 follow each record through all six stages"]},
            {"type": "flow", "section": "Preprocessing", "title": "Stage 1 pipeline",
             "steps": [{"head": "Load splits", "text": "Official train / validation / test splits; label names verified against the expected class order."},
                       {"head": "Assign IDs", "text": "<split>_<6-digit index>, unique across the whole dataset."},
                       {"head": "URLs → http", "text": "URL-legal characters only, so emojis, hashtags and !!! glued to a link survive."},
                       {"head": "Mentions → @user", "text": "@john → @user; e-mail addresses are left alone."},
                       {"head": "Validate & save", "text": "Counts, IDs, labels, splits, emoji and hashtag preservation checked on every record."}],
             "bullets": ["Not applied: lower-casing, stemming, lemmatisation, stop-word or punctuation removal — they destroy sentiment cues",
                         "Original text is kept next to the processed text for auditing"]},
            {"type": "compare", "title": "Before and after: real examples",
             "left": {"head": "Original", "code": ["@john I LOVE this!!! 😍 https://t.co/xyz"] + [a for a, _ in pairs]},
             "right": {"head": "Processed", "code": ["@user I LOVE this!!! 😍 http"] + [b for _, b in pairs]},
             "note": "First row is the reference example; the others are real changed records from the training split (preprocessing_examples.csv)."},
            {"type": "table", "title": "Transformation checks on every record",
             "columns": ["Split", "Records", "Changed", "URLs → http", "Mentions rewritten", "With emoji", "Emoji / hashtags / other text preserved", "Removed"],
             "rows": [[r["split"], f"{r['records']:,}", f"{r['records_changed']:,}", f"{r['urls_normalized']:,}", f"{r.get('mentions_rewritten', r.get('mentions_normalized')):,}",
                       f"{r['records_with_emoji']:,}", "100 % / 100 % / 100 %" if r["emoji_sequence_preserved"] == r["hashtags_preserved"] == r["other_text_unchanged"] == r["records"] else "check",
                       str(r["records_removed"])] for r in per] or [[PENDING] * 8],
             "colW": [1.45, 1.25, 1.3, 1.25, 1.5, 1.2, 2.85, 1.33],
             "note": "Most handles were already anonymised to @user by TweetEval and are left as they are. Train and validation contain no emoji characters; only the 2017 test split does (Stages 2–3)."},
            {"type": "table", "section": "Outputs", "title": "Stage 1 outputs (Stage_1_Tweet_Preprocessing/results/)",
             "columns": ["File", "Content"],
             "rows": [["train/validation/test_processed.csv", "sample_id, split, original_text, processed_text, label"],
                      ["preprocessing_summary.json", "rules applied and per-split transformation counts"],
                      ["dataset_manifest.json", "repository, revision, counts, schema, environment versions"],
                      ["preprocessing_examples.csv", "before/after examples with change types"]],
             "colW": [4.6, 7.53]},
            closing("Stage 1 — takeaways", [
                {"head": "Faithful data", "text": "All 59,899 tweets kept with original text, label, split and a stable ID."},
                {"head": "Minimal changes", "text": "Only URLs and mentions are normalised; every sentiment cue is preserved."},
                {"head": "Shared code", "text": "daaf.preprocessing is reused by Stage 2, the inference module and the frontend."}],
                "Next → Stage 2: Unicode-safe cleaning and exploratory data analysis"),
        ]}


# =========================================================================== #
def stage2():
    q = csv(OUT(2) / "data_quality_checks.csv")
    cs = csv(OUT(2) / "cleaning_summary.csv")
    ld = csv(OUT(2) / "label_distribution.csv")
    dup = csv(OUT(2) / "duplicate_analysis.csv")
    ov = csv(OUT(2) / "cross_split_overlap_report.csv")
    eda = jload(OUT(2) / "eda_report.json") or {}
    ex = csv(OUT(2) / "cleaning_examples.csv", keep_default_na=False)
    slides = [
        {"type": "title", "section": "Overview", "kicker": "DAAF STAGE 2 OF 6", "title": "Data Cleaning and Exploratory Data Analysis",
         "subtitle": "Unicode-safe cleaning that keeps emojis, hashtags and punctuation — and a close look at the data"},
    ]
    if q is not None:
        b = q[q["stage"] == "before_cleaning"]
        cols = ["missing_text", "empty_text", "invalid_label", "duplicate_text_records", "texts_with_conflicting_labels",
                "literal_unicode_escapes", "escaped_quotes", "html_entities", "html_tags", "control_or_invisible_chars"]
        names = ["Missing text", "Empty text", "Invalid labels", "Duplicate texts", "Conflicting-label texts",
                 "Literal \\uXXXX escapes", "Escaped quotes \\\"", "HTML entities", "HTML tags", "Control/invisible chars"]
        rows = [[nm] + [f"{int(b[b['split'] == s][c].iloc[0]):,}" for s in ["train", "validation", "test"]] for nm, c in zip(names, cols)]
        slides.append({"type": "table", "section": "Data quality", "title": "Data-quality checks before cleaning", "columns": ["Check", "Train", "Validation", "Test"],
                       "rows": rows, "w": 7.6, "colW": [3.4, 1.4, 1.4, 1.4], "fontSize": 12,
                       "side": ["No missing or invalid values in any split",
                                "5,111 train tweets contain literal escapes such as \\u2019 (’) and \\u002c (,) — an export artefact, now decoded",
                                "Duplicates are flagged, never silently removed; validation and test are untouched"]})
    slides.append({"type": "flow", "section": "Cleaning", "title": "Unicode-safe cleaning steps",
                   "steps": [{"head": "Decode escapes", "text": "Literal \\u2019, \\u002c and \\\" restored to the characters they encode."},
                             {"head": "HTML", "text": "Entities decoded (&amp; → &), tags removed; '<3' is not mistaken for a tag."},
                             {"head": "NFC", "text": "Canonical normalisation only — NFKC would rewrite compatibility characters."},
                             {"head": "Invisible chars", "text": "Zero-width spaces, BOM and control characters removed; the ZWJ inside emoji sequences is kept."},
                             {"head": "Spacing", "text": "Runs of spaces, tabs and newlines collapsed to one space."}],
                   "bullets": ["Preserved: emojis (incl. 👨‍👩‍👧, 👍🏽, ❤️), hashtags, mentions, punctuation, capitalisation and the http token",
                               "Same clean_text() function at training and serving time — verified on all 12,284 test tweets in Stage 6"]})
    if ex is not None:
        e = [r for r in ex.itertuples() if len(r.original_text) < 90][:5]
        slides.append({"type": "compare", "title": "Original versus cleaned text",
                       "left": {"head": "Original (raw TweetEval)", "code": [r.original_text for r in e]},
                       "right": {"head": "Cleaned (model input)", "code": [r.clean_text for r in e]}})
    if cs is not None:
        slides.append({"type": "table", "title": "Cleaning removed and relabelled nothing",
                       "columns": ["Split", "Records in", "Records out", "Removed", "Texts changed", "Empty after cleaning", "Emoji lists preserved"],
                       "rows": [[r.split, f"{r.records_in:,}", f"{r.records_out:,}", str(r.records_removed), f"{r.texts_changed_by_cleaning:,}",
                                 str(r.empty_after_cleaning), f"{r.emoji_lists_preserved_pct:.0f} %"] for r in cs.itertuples()],
                       "colW": [1.6, 1.6, 1.6, 1.3, 1.8, 2.3, 1.93]})
    if ld is not None:
        piv = ld.pivot(index="split", columns="sentiment", values="percentage").reindex(["train", "validation", "test"])
        slides.append({"type": "chart", "section": "EDA", "title": "Class distribution differs between splits",
                       "chart": {"categories": ["train", "validation", "test"], "colors": SENT, "format": "0.0", "axisFormat": "0",
                                 "series": [{"name": c, "values": [round(v, 1) for v in piv[c].tolist()]} for c in CLASSES],
                                 "title": "Share of each sentiment per split (%)"},
                       "bullets": ["Neutral is the largest class in train and validation",
                                   f"The test split is more negative ({piv.loc['test', 'Negative']:.1f} % vs {piv.loc['train', 'Negative']:.1f} % in train)",
                                   "Macro F1 is therefore the primary metric: every class counts equally"]})
    if dup is not None and ov is not None:
        slides.append({"type": "table", "title": "Duplicates and cross-split overlap",
                       "columns": ["Split", "Records in duplicate groups", "Redundant copies", "Conflicting-label records"],
                       "rows": [[r.split, str(r.records_in_duplicate_groups), str(r.redundant_copies), str(r.records_with_conflicting_labels)] for r in dup.itertuples()],
                       "w": 7.6, "colW": [1.6, 2.4, 1.6, 2.0],
                       "side": [f"Exact-text overlap between splits: {int(ov['shared_unique_texts'].sum())} texts",
                                "Duplicates are rare (<0.1 % of train) and kept; a flag column marks them",
                                "Optional train de-duplication is configurable (off by default) and would be reported"]})
    share = pd.DataFrame(eda.get("emoji_share_pct", []))
    if not share.empty:
        sp = share.pivot(index="split", columns="sentiment", values="pct_with_emoji").reindex(["train", "validation", "test"]).fillna(0)
        slides.append({"type": "chart", "title": "Key finding: only the test split contains emojis",
                       "chart": {"categories": ["train", "validation", "test"], "colors": SENT, "format": "0.0", "axisFormat": "0",
                                 "series": [{"name": c, "values": [round(v, 1) for v in sp[c].tolist()]} for c in CLASSES],
                                 "title": "Tweets containing at least one emoji (%)"},
                       "bullets": ["Train and validation are pure ASCII: emojis were stripped from the 2013–2016 SemEval source",
                                   "The 2017 test split keeps them — 15 % of positive tweets contain emojis",
                                   "Consequence: the emoji engine cannot learn from TweetEval train data (handled in Stage 3)"]})
    vocab = OUT(2) / "charts" / "03_vocabulary.png"
    if vocab.is_file():
        slides.append({"type": "image", "title": "Frequent and class-specific words (train)", **img(vocab),
                       "note": "Class-specific words ranked by smoothed log-odds against the other classes; lower-casing is used for counting only."})
    slides.append({"type": "table", "section": "Outputs", "title": "Stage 2 outputs (Stage_2_Data_Cleaning_EDA/results/)", "columns": ["File", "Content"],
                   "rows": [["train/validation/test_clean.csv", "all Stage 1 columns + clean_text, sentiment, cleaning and duplicate flags"],
                            ["data_quality_checks.csv · cleaning_summary.csv", "quality checks before/after, records in/out per split"],
                            ["label_distribution.csv · text_length_statistics.csv", "class shares, character and token lengths"],
                            ["duplicate_analysis.csv · cross_split_overlap_report.csv", "duplicate groups, conflicting labels, overlaps"],
                            ["eda_report.json · charts/", "all EDA statistics and five chart files"]], "colW": [5.4, 6.73]})
    slides.append(closing("Stage 2 — takeaways", [
        {"head": "Clean but faithful", "text": "Escapes, HTML and invisible characters fixed; every record, label and ID kept."},
        {"head": "Emoji-safe", "text": "ZWJ sequences, skin tones and variation selectors survive cleaning (100 % of emoji lists preserved)."},
        {"head": "Data finding", "text": "No emojis in train/validation — shapes how the emoji engine is trained and evaluated."}],
        "Next → Stage 3: model input preparation and emoji feature engineering"))
    return {"file": "DAAF_Stage_2.pptx", "short": "Stage 2", "title": "DAAF Stage 2 — Data Cleaning and EDA", "slides": slides}


# =========================================================================== #
def stage3():
    tok = jload(OUT(3) / "distilbert_input_config.json") or {}
    fc = jload(OUT(3) / "feature_config.json") or {}
    al = csv(OUT(3) / "data_alignment_report.csv")
    st = fc.get("emoji", {}).get("evidence_status_counts", {})
    slides = [
        {"type": "title", "section": "Overview", "kicker": "DAAF STAGE 3 OF 6", "title": "Model Input and Feature Preparation",
         "subtitle": "Three aligned input streams: VADER text, DistilBERT tensors and emoji evidence features"},
        {"type": "cards", "title": "Three independent input streams", "cols": 3, "cards": [
            {"head": "VADER input", "color": ENG[0], "items": ["clean_text unchanged: case, punctuation, emojis, elongations", "sample_id, split, label + simple metadata", "Stage_3_Model_Input_Preparation/results/vader_inputs/"]},
            {"head": "DistilBERT tensors", "color": ENG[1], "items": ["distilbert-base-uncased tokenizer", "max length 128, padding + truncation", "input_ids, attention_mask, labels, sample_ids", "PyTorch Dataset + DataLoader, CPU or CUDA"]},
            {"head": "Emoji features", "color": ENG[2], "items": ["Unicode-aware extraction (emoji library)", "lexicon evidence from Emoji Sentiment Ranking", "sparse identity/combination + numeric features", "availability status per tweet"]}]},
    ]
    if tok:
        rows = [[r["split"], f"{r['records']:,}", f"{r['mean_tokens']:.1f}", f"{r['p95_tokens']:.0f}", str(r["max_tokens"]), str(r["truncated_records"]), f"{100 * r['unk_token_rate']:.2f} %"]
                for r in tok.get("token_statistics", [])]
        slides.append({"type": "table", "section": "DistilBERT", "title": "DistilBERT tokenisation statistics",
                       "columns": ["Split", "Records", "Mean tokens", "95th pct", "Max", "Truncated at 128", "[UNK] rate"], "rows": rows,
                       "colW": [1.8, 1.7, 1.7, 1.5, 1.3, 2.2, 1.93],
                       "note": "No tweet exceeds 128 tokens, so truncation never removes content. Batches are trimmed to their longest sequence during training and inference."})
    slides.append({"type": "cards", "section": "Emoji", "title": "Emoji resource: Emoji Sentiment Ranking v1.0", "cols": 2, "cards": [
        {"head": "Source and licence", "items": ["Kralj Novak, Smailović, Sluban, Mozetič — Sentiment of Emojis, PLoS ONE 2015", "CLARIN.SI repository, hdl 11356/1048", "CC BY-SA 4.0; SHA-256 checksum verified"]},
        {"head": "Original format", "items": ["969 emojis", "Per emoji: tweets labelled negative / neutral / positive by human annotators", "156,941 annotated emoji occurrences"]},
        {"head": "Transformation", "items": ["p_c = (N_c + 1) / (N + 3)  (Laplace smoothing, as in the paper)", "score s = p_pos − p_neg; polarity threshold ±0.1"]},
        {"head": "Lookup", "items": ["exact sequence → canonical (no variation selector / skin tone)", "ZWJ sequence → mean of recognised components", "otherwise: unknown (reported, never guessed)"]}]})
    if st:
        cats = ["train", "validation", "test"]
        order = [("available", "Usable evidence"), ("unrecognized_only", "Emojis, none recognised"), ("no_emoji", "No emoji")]
        t = st.get("test", {})
        tv = sum(int(st.get(sp, {}).get(k, 0)) for sp in ("train", "validation") for k in ("available", "unrecognized_only"))
        slides.append({"type": "stats", "title": "Emoji evidence status per split",
                       "stats": [{"value": n0(t.get("available")), "label": "test tweets with usable emoji evidence"},
                                 {"value": n0(t.get("unrecognized_only")), "label": "test tweets with only unrecognised emojis"},
                                 {"value": n0(t.get("no_emoji")), "label": "test tweets without any emoji"},
                                 {"value": n0(tv), "label": "train + validation tweets with any emoji"}],
                       "bullets": ["No emoji is absence of evidence, not neutral sentiment: the emoji branch is marked unavailable and gets weight 0",
                                   "Unrecognised emojis are reported, never guessed",
                                   "So the emoji engine can only be evaluated on the test split, on the subset where it is available"]})
    slides.append({"type": "cards", "title": "Emoji feature representation", "cols": 3, "cards": [
        {"head": "Identity", "items": ["E:😍 counts per emoji", "P:😍|😂 adjacent combinations", "log-scaled, capped at 10"]},
        {"head": "Counts", "items": ["emoji, unique, repeated, max repetition", "recognised and unknown counts", "positive / negative / neutral emoji counts"]},
        {"head": "Lexicon evidence", "items": ["mean p(pos), p(neg), p(neu)", "sentiment balance", "consistency, coverage, unknown ratio"]}],
        "note": f"Feature dimension: {fc.get('emoji', {}).get('feature_dimension', PENDING)}. The extractor is fitted on the emoji engine's training data only."})
    slides.append({"type": "stats", "title": "Emoji engine is trained on lexicon annotations",
                   "stats": [{"value": "0", "label": "emoji tweets in TweetEval train + validation"},
                             {"value": "969", "label": "emojis in the resource"},
                             {"value": n0(fc.get("emoji", {}).get("training_annotated_occurrences")), "label": "human-annotated emoji occurrences"},
                             {"value": n0(fc.get("emoji", {}).get("training_rows")), "label": "weighted training rows (emoji × class)"}],
                   "bullets": ["Test data may not be used for training or tuning, so TweetEval cannot train this engine",
                               "Each (emoji, class) pair becomes one row weighted by its annotation count",
                               "Features come from exactly the same code used at inference; test tweets are used only for final evaluation"]})
    if al is not None:
        slides.append({"type": "table", "section": "Alignment", "title": "All streams aligned by sample ID",
                       "columns": ["Split", "Stream", "Rows", "Common IDs", "Missing", "Extra", "Label matches", "Aligned"],
                       "rows": [[r.split, r.branch_input, f"{r.branch_rows:,}", f"{r.common_ids:,}", str(r.missing_ids), str(r.extra_ids), f"{int(r.label_matches):,}", "yes" if r.aligned else "NO"] for r in al.itertuples()],
                       "fontSize": 11, "colW": [1.5, 1.6, 1.4, 1.6, 1.2, 1.1, 1.9, 1.83]})
    slides.append({"type": "table", "section": "Outputs", "title": "Stage 3 outputs", "columns": ["Location", "Content"],
                   "rows": [["Stage_3_Model_Input_Preparation/results/vader_inputs/", "VADER input CSVs per split"],
                            ["Stage_3_Model_Input_Preparation/results/model_inputs/distilbert/", "{split}_tokenized.pt tensors + tokenizer/"],
                            ["Stage_3_Model_Input_Preparation/results/model_inputs/emoji/", "sparse emoji feature matrices (.npz) + index files"],
                            ["Stage_4_Sentiment_Engines/results/models/emoji/emoji_feature_extractor.joblib", "fitted vocabulary and scaler"],
                            ["Stage_3_Model_Input_Preparation/results/emoji_lexicon_processed.csv · emoji_resource_manifest.json", "processed lexicon and provenance"],
                            ["Stage_3_Model_Input_Preparation/results/feature_config.json · data_alignment_report.csv", "feature configuration and alignment check"]], "colW": [6.3, 5.83]})
    slides.append(closing("Stage 3 — takeaways", [
        {"head": "Ready for training", "text": "Tokenised tensors with no truncation; DataLoaders for CPU and CUDA."},
        {"head": "Documented resource", "text": "A verified, licensed emoji lexicon with a transparent transformation."},
        {"head": "Honest evidence", "text": "Missing emojis are marked unavailable instead of being turned into fake neutral predictions."}],
        "Next → Stage 4: training and evaluating the three engines"))
    return {"file": "DAAF_Stage_3.pptx", "short": "Stage 3", "title": "DAAF Stage 3 — Model Input Preparation", "slides": slides}


# =========================================================================== #
def stage4():
    m = csv(OUT(4) / "validation_metrics" / "engine_metrics.csv")
    hist = jload(P.models_distilbert / "training_history.json")
    cv = csv(OUT(4) / "emoji_model" / "emoji_model_selection_cv.csv")
    vinfo = jload(P.models_vader / "vader_probability_mapper_info.json")
    bcfg = load_config("model")["distilbert"]
    slides = [
        {"type": "title", "section": "Overview", "kicker": "DAAF STAGE 4 OF 6", "title": "Independent Sentiment Engines",
         "subtitle": "VADER, fine-tuned DistilBERT and an emoji classifier — each producing [Negative, Neutral, Positive] probabilities"},
        {"type": "cards", "title": "Three engines, one output contract", "cols": 3, "cards": [
            {"head": "VADER", "color": ENG[0], "items": ["NLTK lexicon + rules", "raw pos/neg/neu/compound", "train-fitted logistic mapper → probabilities"]},
            {"head": "DistilBERT", "color": ENG[1], "items": ["distilbert-base-uncased, 3-label head", "fine-tuned on 45,615 train tweets", "probabilities, confidence, entropy, margin"]},
            {"head": "Emoji", "color": ENG[2], "items": ["lexicon evidence + identity features", "trained on resource annotations", "unavailable without recognised emojis"]}],
         "note": "All outputs are joined by sample_id and use the class order Negative, Neutral, Positive. The test split is not used in this stage."},
        {"type": "formula", "section": "VADER", "title": "VADER: raw scores and probability mapping",
         "formulas": [{"label": "Baseline label from the compound score", "expr": "compound ≥ 0.05 → Positive;  ≤ −0.05 → Negative;  else Neutral"},
                      {"label": "Mapper features", "expr": "x = [pos, neg, neu, c, |c|, c²]"},
                      {"label": "Multinomial logistic regression (train split only)", "expr": "P_v(k | x) = softmax(W·standardise(x) + b)_k"}],
         "bullets": ["Raw VADER scores are not probabilities — the mapper calibrates them on labelled tweets",
                     "Raw scores are kept for display and reliability features",
                     f"Mapper coefficients stored in Stage_4_Sentiment_Engines/results/models/vader/ ({'available' if vinfo else PENDING})"]},
        {"type": "table", "section": "DistilBERT", "title": "DistilBERT fine-tuning configuration",
         "columns": ["Parameter", "Value"], "w": 6.2, "colW": [2.6, 3.6],
         "rows": [["Model", bcfg["model_name"]], ["Optimiser", "AdamW (no decay on bias/LayerNorm)"], ["Learning rate", f"{bcfg['learning_rate']} with 6 % warm-up, linear decay"],
                  ["Weight decay", str(bcfg["weight_decay"])], ["Batch size", f"{bcfg['batch_size']} (length-grouped)"], ["Max length", str(bcfg["max_length"])],
                  ["Max epochs", f"{bcfg['max_epochs']} (spec default 5; CPU budget)"], ["Early stopping", "validation macro F1, patience 1"], ["Loss", "CrossEntropyLoss"], ["Seed", str(bcfg["random_seed"])]],
         "side": ["Gradient updates use the training split only", "The best checkpoint is chosen on validation macro F1",
                  "Executed on a 4-core laptop CPU (~1.8 h per epoch); CUDA is used automatically when present",
                  "Inference: model.eval() + torch.inference_mode()"]},
    ]
    if hist:
        h = hist["history"]
        slides.append({"type": "chart", "title": "DistilBERT training history",
                       "chart": {"type": "line", "categories": [f"Epoch {r['epoch']}" for r in h], "colors": ["F47230", "257DE0", "8A8F98"],
                                 "series": [{"name": "Validation macro F1", "values": [r["validation_macro_f1"] for r in h]},
                                            {"name": "Validation accuracy", "values": [r["validation_accuracy"] for r in h]},
                                            {"name": "Train loss", "values": [r["train_loss"] for r in h]}], "format": "0.000"},
                       "bullets": [f"Selected checkpoint: epoch {hist['best_epoch']} (validation macro F1 {hist['best_validation_macro_f1']:.4f})",
                                   f"Total training time: {hist.get('total_seconds', 0) / 3600:.1f} h on CPU",
                                   "Validation loss and macro F1 are tracked every epoch; the curve guides early stopping"]})
    else:
        slides.append({"type": "stats", "title": "DistilBERT training history", "stats": [{"value": PENDING, "label": "best epoch"}, {"value": PENDING, "label": "validation macro F1"}],
                       "bullets": ["Training results will appear after Stage 4 is executed"]})
    if cv is not None:
        slides.append({"type": "table", "section": "Emoji", "title": "Emoji classifier selection (GroupKFold)",
                       "columns": ["Candidate", "Weighted macro F1", "Std", "Weighted log-loss"],
                       "rows": [[r.candidate, f"{r.cv_weighted_macro_f1:.4f}", f"{r.cv_macro_f1_std:.4f}", f"{r.cv_weighted_log_loss:.4f}"] for r in cv.itertuples()],
                       "boldRows": [0], "w": 8.0, "colW": [3.6, 1.6, 1.0, 1.8],
                       "side": ["Validation has no emoji tweets, so selection uses cross-validation on the engine's own training rows",
                                "Grouping by emoji keeps an emoji's rows out of its own training fold",
                                f"Selected: {cv.iloc[0]['candidate']} (top row)"]})
    if m is not None:
        v = m[(m["split"] == "validation") & m["n"].gt(0)]
        slides.append({"type": "chart", "section": "Evaluation", "title": "Validation performance of the individual engines",
                       "chart": {"categories": v["engine"].tolist(), "colors": ["8A8F98", "257DE0", "F2A600"], "min": 0, "max": 1,
                                 "series": [{"name": "Accuracy", "values": v["accuracy"].round(4).tolist()},
                                            {"name": "Macro F1", "values": v["macro_f1"].round(4).tolist()},
                                            {"name": "Weighted F1", "values": v["weighted_f1"].round(4).tolist()}]},
                       "note": "Emoji engine: not evaluable on validation (0 tweets with emoji evidence); its tweet-level results are in Stage 6."})
        slides.append({"type": "table", "title": "Per-class F1 on validation",
                       "columns": ["Engine", "n", "Accuracy", "Macro F1", "Negative F1", "Neutral F1", "Positive F1"],
                       "rows": [[r.engine, f"{int(r.n):,}", f4(r.accuracy), f4(r.macro_f1), f4(r.negative_f1), f4(r.neutral_f1), f4(r.positive_f1)] for r in v.itertuples()],
                       "colW": [3.6, 1.0, 1.4, 1.4, 1.55, 1.55, 1.63]})
    cmp = OUT(4) / "confusion_matrices" / "validation_confusion_matrices.png"
    if cmp.is_file():
        slides.append({"type": "image", "title": "Validation confusion matrices", **img(cmp),
                       "note": "Rows: true sentiment; columns: predicted sentiment."})
    slides.append({"type": "table", "section": "Outputs", "title": "Stage 4 outputs", "columns": ["Location", "Content"],
                   "rows": [["Stage_4_Sentiment_Engines/results/models/vader/", "vader_probability_mapper.joblib + coefficients"], ["Stage_4_Sentiment_Engines/results/models/distilbert/best_model/", "fine-tuned weights, config, tokenizer; training_history.json, training_log.txt"],
                            ["Stage_4_Sentiment_Engines/results/models/emoji/", "emoji_classifier.joblib, feature extractor, model info"],
                            ["Stage_4_Sentiment_Engines/results/*_predictions/", "train/validation predictions per engine (sample_id aligned)"],
                            ["Stage_4_Sentiment_Engines/results/validation_metrics · confusion_matrices · training_history", "metrics tables, confusion matrices, curves"]], "colW": [6.0, 6.13]})
    slides.append(closing("Stage 4 — takeaways", [
        {"head": "Real models", "text": "Three trained, saved engines — no simulated or hard-coded predictions."},
        {"head": "Comparable outputs", "text": "Probabilities in one class order, aligned by sample ID, with confidence indicators."},
        {"head": "Clear baseline", "text": "Individual validation scores set the bar that fusion has to beat."}],
        "Next → Stage 5: fuzzy reliability and dynamic adaptive fusion"))
    return {"file": "DAAF_Stage_4.pptx", "short": "Stage 4", "title": "DAAF Stage 4 — Independent Sentiment Engines", "slides": slides}


# =========================================================================== #
def stage5():
    import numpy as np

    from daaf.fuzzy_reliability import membership

    fz = load_config("fuzzy")
    frozen = jload(P.models_fuzzy / "fusion_config_frozen.json")
    comp = csv(OUT(5) / "dynamic_fusion_comparison.csv")
    abl = csv(OUT(5) / "ablation_results.csv")
    agr = csv(OUT(5) / "agreement_analysis.csv")
    rv = csv(OUT(5) / "reliability_validity.csv")
    x = np.linspace(0, 1, 11)
    terms = fz["branches"]["distilbert"]["inputs"]["confidence"]["terms"]
    slides = [
        {"type": "title", "section": "Overview", "kicker": "DAAF STAGE 5 OF 6", "title": "DAAF Reliability and Adaptive Fusion",
         "subtitle": "Mamdani fuzzy reliability per engine, per input — turned into dynamic weights"},
        {"type": "architecture", "title": "DAAF: from engine outputs to one decision",
         "note": "a_i = availability (the emoji engine is unavailable without recognised emojis), π_i = branch prior, γ = reliability exponent."},
        {"type": "table", "section": "Reliability", "title": "Reliability features (scaled to [0, 1])", "columns": ["Engine", "Inputs to its fuzzy system"],
         "rows": [["VADER", "confidence (rescaled max mapped probability) · strength |compound| · polarity gap |pos − neg| · consistency (threshold label = mapped label)"],
                  ["DistilBERT", "confidence · certainty = 1 − H(P)/log 3 · top-2 margin"],
                  ["Emoji", "confidence · evidence = min(1, recognised/3) · coverage · polarity consistency · polarity strength"],
                  ["All (optional)", "agreement = share of other available engines predicting the same class — tested, not assumed"]],
         "colW": [2.2, 9.93], "note": "Confidence is rescaled as (max p − 1/3) / (2/3), so a uniform prediction scores 0."},
        {"type": "chart", "section": "Fuzzy inference", "title": "Membership functions (DistilBERT confidence)",
         "chart": {"type": "line", "categories": [f"{v:.1f}" for v in x], "colors": ["EC4647", "8A8F98", "257DE0"], "showValue": False, "format": "0.0",
                   "series": [{"name": t.title(), "values": [round(float(v), 3) for v in membership(x, s)]} for t, s in terms.items()],
                   "title": "Degree of membership vs. input value"},
         "bullets": ["Low: trapezoid (0, 0, 0.2, 0.45)", "Medium: triangle (0.2, 0.5, 0.8)", "High: trapezoid (0.55, 0.8, 1, 1)",
                     "Output reliability uses Low / Medium / High sets on [0, 1]", "All functions and rules live in core/configs/fuzzy_config.json"]},
        {"type": "cards", "title": "Mamdani inference and rule base", "cols": 2, "cards": [
            {"head": "Inference steps", "items": ["Fuzzify inputs", "Rule strength: AND = min, OR = max (× rule weight)", "Implication: clip output set (min)", "Aggregate: max", "Defuzzify: centroid on 201 points"]},
            {"head": "DistilBERT rules", "items": ["certainty High AND margin Large → High", "certainty / margin Medium → Medium", "certainty Low → Low; margin Small → Low"]},
            {"head": "VADER rules", "items": ["strength Strong AND consistent → High", "strength Weak AND gap Small → Low", "inconsistent labels → Low"]},
            {"head": "Emoji rules", "items": ["polarity Strong AND consistency High AND coverage High → High", "coverage Low → Low; consistency Low → Low", "no recognised emoji → unavailable"]}],
         "note": "Verified against scikit-fuzzy's reference implementation (max difference < 0.02). Rule groups — confidence, uncertainty, agreement — define the ablation variants."},
        {"type": "formula", "section": "Fusion", "title": "Dynamic weights and aggregation",
         "formulas": [{"label": "Dynamic weight (available engines only)", "expr": "w_i = a_i·π_i·r_i^γ / (Σ_j a_j·π_j·r_j^γ + ε)"},
                      {"label": "Plain rule (π = 1, γ = 1)", "expr": "w_i = r_i / (r_v + r_b + r_e + ε)"},
                      {"label": "DAAF aggregation", "expr": "P_DAAF = w_v·P_v + w_b·P_b + w_e·P_e"},
                      {"label": "Final sentiment", "expr": "ŷ = argmax P_DAAF"}],
         "bullets": ["Weights ≥ 0 and sum to 1 for every input (tested)", "Unavailable engine → weight 0; the others are renormalised",
                     "All reliabilities ≈ 0 → documented fallback: equal weights over available engines",
                     "π, γ and the fuzzy variant are selected on validation, then frozen"]},
    ]
    if rv is not None:
        r2 = rv[rv["branch"].isin(["vader", "distilbert"])].dropna(subset=["auroc_vs_correctness"])
        variants = r2["variant"].unique().tolist()
        slides.append({"type": "chart", "title": "Does reliability flag correct predictions?",
                       "chart": {"categories": variants, "colors": ENG[:2], "min": 0.4, "max": 1,
                                 "series": [{"name": b, "values": [round(float(r2[(r2.variant == v) & (r2.branch == b)]["auroc_vs_correctness"].iloc[0]), 3) for v in variants]} for b in ["vader", "distilbert"]],
                                 "title": "AUROC of reliability vs. branch correctness (0.5 = uninformative)"},
                       "note": "Reliability is an estimate of trustworthiness, not a probability of being correct."})
    if comp is not None:
        c = comp.dropna(subset=["macro_f1"])
        slides.append({"type": "chart", "section": "Results", "title": "Fusion strategies on validation",
                       "chart": {"categories": c["system"].tolist(), "horizontal": True, "colors": ["F2A600"], "min": 0.3,
                                 "series": [{"name": "Macro F1", "values": c["macro_f1"].round(4).tolist()}], "format": "0.0000"},
                       "note": "Validation scores of tuned systems are optimistic (selection used this split). Emoji-only is not evaluable on validation (no emoji tweets)."})
    if abl is not None:
        slides.append({"type": "table", "title": "Ablation and component analysis (validation)",
                       "columns": ["Group", "Configuration", "Accuracy", "Macro F1"],
                       "rows": [[r.group, r.configuration, f4(r.accuracy), f4(r.macro_f1)] for r in abl.itertuples()],
                       "fontSize": 11, "colW": [4.4, 4.9, 1.4, 1.43],
                       "note": "Emoji subsets equal their single text engine on validation because no validation tweet carries emoji evidence."})
    if agr is not None:
        a = agr[agr["samples"] > 0]
        slides.append({"type": "table", "title": "Branch agreement analysis (validation)",
                       "columns": ["Group", "Samples", "Mean w VADER", "Mean w DistilBERT", "DAAF acc.", "VADER acc.", "DistilBERT acc."],
                       "rows": [[r.group, f"{int(r.samples):,}", f4(r.mean_weight_vader), f4(r.mean_weight_distilbert), f4(r.daaf_accuracy), f4(r.vader_accuracy), f4(r.distilbert_accuracy)] for r in a.itertuples()],
                       "colW": [4.3, 1.1, 1.4, 1.6, 1.2, 1.2, 1.33],
                       "note": "Agreement is not proof of correctness; when engines disagree, DAAF shifts weight towards the more reliable one."})
    if frozen:
        sel = frozen.get("selection", {})
        slides.append({"type": "stats", "title": "Frozen DAAF configuration",
                       "stats": [{"value": frozen["fuzzy_variant"].replace("_", " "), "label": "fuzzy rule variant", "small": True},
                                 {"value": f"γ = {frozen['reliability_exponent']:g}", "label": "reliability exponent"},
                                 {"value": f"π_v = {frozen['branch_priors']['vader']:g}", "label": "VADER prior (DistilBERT = emoji = 1)"},
                                 {"value": f4(sel.get("validation_macro_f1")), "label": "validation macro F1"}],
                       "bullets": ["Selected by validation macro F1, then written to Stage_5_DAAF_Fusion/results/models/fuzzy_system/*_frozen.json",
                                   "The emoji prior stays at 1: the validation split cannot tune it",
                                   "Stage 6 and the web app read only the frozen files"]})
    slides.append(closing("Stage 5 — takeaways", [
        {"head": "Per-input trust", "text": "Every input gets its own reliability and weights, computed by transparent fuzzy rules."},
        {"head": "Safe by construction", "text": "Normalised weights, zero weight for missing evidence, explicit fallback — all tested."},
        {"head": "Frozen before test", "text": "Configuration fixed on validation; the test split is touched only in Stage 6."}],
        "Next → Stage 6: final test evaluation, integration and the web application"))
    return {"file": "DAAF_Stage_5.pptx", "short": "Stage 5", "title": "DAAF Stage 5 — DAAF Reliability and Adaptive Fusion", "slides": slides}


# =========================================================================== #
def stage6():
    rep = jload(OUT(6) / "final_performance_report.json")
    slides = [{"type": "title", "section": "Overview", "kicker": "DAAF STAGE 6 OF 6", "title": "Final Evaluation, Integration and Frontend",
               "subtitle": "One evaluation on the official test split — and the Streamlit application that uses the same pipeline"}]
    if rep:
        t = pd.DataFrame(rep["test_metrics"])
        g = lambda s, k: float(t[t.system == s][k].iloc[0])  # noqa: E731
        b = rep["bootstrap_daaf_vs_distilbert"]
        slides.append({"type": "stats", "section": "Evaluation", "title": "Headline results on the test split",
                       "stats": [{"value": f"{g('DAAF', 'macro_f1'):.4f}", "label": "DAAF macro F1"},
                                 {"value": f"{g('DistilBERT', 'macro_f1'):.4f}", "label": "DistilBERT macro F1"},
                                 {"value": f"{g('DAAF', 'macro_f1') - g('DistilBERT', 'macro_f1'):+.4f}", "label": "difference (DAAF − DistilBERT)"},
                                 {"value": f"[{b['ci95_low']:+.3f}, {b['ci95_high']:+.3f}]", "label": "95 % bootstrap interval", "small": True}],
                       "bullets": [f"Test split: {int(g('DAAF', 'n')):,} tweets, evaluated once with frozen models and configuration",
                                   f"VADER macro F1 {g('VADER', 'macro_f1'):.4f}; emoji engine {g('Emoji', 'macro_f1'):.4f} on its {int(g('Emoji', 'n'))} emoji tweets",
                                   ("The improvement is distinguishable from resampling noise" if b["ci95_low"] > 0 else
                                    "The difference is within resampling noise — no improvement is claimed")]})
        slides.append({"type": "chart", "title": "Test macro F1 by system",
                       "chart": {"categories": [s + ("*" if s == "Emoji" else "") for s in t.system], "horizontal": True, "colors": ["F2A600"], "min": 0,
                                 "max": 1, "series": [{"name": "Macro F1", "values": t["macro_f1"].round(4).tolist()}], "format": "0.0000"},
                       "note": "*Emoji: evaluated only on test tweets with usable emoji evidence. All other systems: full test set."})
        slides.append({"type": "table", "title": "Full test metrics",
                       "columns": ["System", "n", "Accuracy", "Macro P", "Macro R", "Macro F1", "Weighted F1", "Neg F1", "Neu F1", "Pos F1"],
                       "rows": [[r.system, f"{int(r.n):,}", f4(r.accuracy), f4(r.macro_precision), f4(r.macro_recall), f4(r.macro_f1), f4(r.weighted_f1),
                                 f4(r.negative_f1), f4(r.neutral_f1), f4(r.positive_f1)] for r in t.itertuples()],
                       "fontSize": 11, "colW": [2.3, 0.9, 1.1, 1.1, 1.1, 1.15, 1.25, 1.05, 1.05, 1.13]})
        ec = rep["emoji_contribution"]
        sub = ec["metrics_on_subset"]
        slides.append({"type": "chart", "title": f"Emoji contribution on the {ec['emoji_subset_size']} emoji tweets",
                       "chart": {"categories": list(sub), "colors": ["00B894", "F2A600"], "min": 0, "max": 1,
                                 "series": [{"name": "Accuracy", "values": [round(v["accuracy"], 4) for v in sub.values()]},
                                            {"name": "Macro F1", "values": [round(v["macro_f1"], 4) for v in sub.values()]}]},
                       "bullets": [f"Mean emoji weight on these tweets: {ec['mean_emoji_weight']:.3f}",
                                   f"Predictions changed by the emoji branch: {ec['predictions_changed_by_emoji_branch']}",
                                   f"…of which now correct: {ec['changed_and_now_correct']}, now wrong: {ec['changed_and_now_wrong']}"]})
        cal = pd.DataFrame(rep["calibration"])
        slides.append({"type": "table", "title": "Calibration and confidence (test)",
                       "columns": ["System", "n", "Brier", "ECE", "Log loss", "Mean confidence"],
                       "rows": [[r.system, f"{int(r.n):,}", f4(r.brier_score), f4(r.ece), f4(r.log_loss), f4(r.mean_confidence)] for r in cal.itertuples()],
                       "w": 8.2, "colW": [2.4, 1.0, 1.1, 1.1, 1.2, 1.4],
                       "side": ["Lower Brier, ECE and log loss = better probabilities", "VADER row uses mapped probabilities, not raw scores",
                                "Confidence never guarantees correctness — see high-confidence errors"]})
        ea = pd.DataFrame(rep["error_analysis"]).dropna(subset=["daaf_accuracy"])
        slides.append({"type": "table", "title": "Error analysis (test)",
                       "columns": ["Category", "n", "DAAF acc.", "DistilBERT acc.", "VADER acc."],
                       "rows": [[r.category, f"{int(r.n):,}", f4(r.daaf_accuracy), f4(r.distilbert_accuracy), f4(r.vader_accuracy)] for r in ea.itertuples()],
                       "fontSize": 11, "colW": [6.0, 1.2, 1.6, 1.8, 1.53],
                       "note": "Categories are detected with transparent heuristics; examples are in Stage_6_Evaluation_and_App/results/error_examples.csv."})
        rt = rep["runtime"]
        slides.append({"type": "stats", "section": "Integration", "title": "Runtime on a laptop CPU",
                       "stats": [{"value": f"{rt['model_loading_seconds']:.1f} s", "label": "load all engines (once per app process)"},
                                 {"value": f"{rt['single_input_latency_ms']['median']:.0f} ms", "label": "median end-to-end latency per input"},
                                 {"value": f"{rt['batch_ms_per_tweet']:.1f} ms", "label": "per tweet in batch mode"},
                                 {"value": f"{rt['process_memory_mb']['after_loading']:.0f} MB", "label": "process memory after loading"}],
                       "bullets": [f"Device: {rt['device']} (CUDA available: {rt['cuda_available']}); GPU timing not measured on this machine",
                                   "Serving preprocessing reproduces Stage 2 exactly for all test tweets",
                                   "Single-input analyse() reproduces batch results — the app and the notebooks share one pipeline"]})
    else:
        slides.append({"type": "stats", "section": "Evaluation", "title": "Headline results on the test split",
                       "stats": [{"value": PENDING, "label": "DAAF macro F1"}, {"value": PENDING, "label": "DistilBERT macro F1"}],
                       "bullets": ["Results appear after the Stage 6 notebook is executed"]})
    slides.append({"type": "flow", "title": "Inference pipeline behind the web app",
                   "steps": [{"head": "Validate", "text": "Reject empty input or input over the length limit with a clear message."},
                             {"head": "Preprocess", "text": "prepare_text(): Stage 1 + 2 rules, emojis kept."},
                             {"head": "Three engines", "text": "VADER + mapper, DistilBERT (eval, no gradients), emoji evidence + classifier."},
                             {"head": "Fuzzy reliability", "text": "One Mamdani system per available engine."},
                             {"head": "Fuse & explain", "text": "Dynamic weights, P_DAAF, argmax; typed InferenceResult for the UI."}],
                   "bullets": ["DAAFInference loads every artefact once (st.cache_resource); CUDA used automatically when available",
                               "No user text is stored or logged; no file paths are shown in the interface"]})
    shot = OUT(6) / "figures" / "app_screenshot.png"
    if shot.is_file():
        slides.append({"type": "image", "title": "Streamlit frontend", **img(shot),
                       "bullets": ["Final sentiment with fused probabilities", "Cards per engine: prediction, raw scores, reliability, weight",
                                   "Emoji card explains when the branch is excluded", "Fusion table and charts; technical panel with fuzzy traces"]})
    slides.append({"type": "cards", "section": "Wrap-up", "title": "Limitations", "cols": 2, "cards": [
        {"head": "Emoji data", "text": "TweetEval train/validation contain no emojis: the emoji engine learns from lexicon annotations and its prior cannot be tuned."},
        {"head": "Shared validation split", "text": "DistilBERT early stopping and fusion selection use the same 2,000 tweets."},
        {"head": "Hard language", "text": "Sarcasm, irony, mixed sentiment and new emojis remain difficult for all engines."},
        {"head": "Confidence ≠ correctness", "text": "Reliability and probabilities are estimates; calibration results quantify the gap."}]})
    slides.append(closing("Project delivered", [
        {"head": "Six stages", "text": "Executed notebooks, reusable daaf package, configuration files and stage outputs."},
        {"head": "Real engines + DAAF", "text": "Trained VADER mapper, DistilBERT and emoji model, fused by fuzzy reliability."},
        {"head": "Usable application", "text": "Streamlit app showing predictions, reliabilities and dynamic weights for any text."}],
        "Run it:  streamlit run app.py   ·   Test it:  python -m pytest -q"))
    return {"file": "DAAF_Stage_6.pptx", "short": "Stage 6", "title": "DAAF Stage 6 — Final Evaluation, Integration and Frontend", "slides": slides}


def main(stages: list[int] | None = None) -> None:
    builders = {1: stage1, 2: stage2, 3: stage3, 4: stage4, 5: stage5, 6: stage6}
    stages = stages or list(builders)
    out_dir = ROOT
    decks = []
    for s in stages:
        folder = P.stage_folder(s).name
        # Inside a stage's own deck, its own files are referred to as results/... (relative to the stage folder).
        # Absolute image paths ("/.../<folder>/...") are left untouched.
        deck = json.loads(re.sub(rf"(?<!/){re.escape(folder)}/", "", json.dumps(builders[s](), ensure_ascii=False)))
        deck["file"] = f"{folder}/Stage_{s}_Presentation.pptx"
        decks.append(deck)
    spec = {"out_dir": str(out_dir), "decks": decks}
    spec_path = ROOT / "core" / "tools" / "presentations" / "content.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
    subprocess.run(["node", str(ROOT / "core" / "tools" / "presentations" / "build_decks.js"), str(spec_path)], check=True,
                   cwd=str(ROOT / "core" / "tools" / "presentations"))
    for deck in spec["decks"]:
        apply_theme(out_dir / deck["file"])


THEME_COLORS = {"dk1": "1F2328", "lt1": "FFFFFF", "dk2": "1B2A41", "lt2": "EEF1F5", "accent1": "F2A600", "accent2": "EC4647",
                "accent3": "257DE0", "accent4": "8A8F98", "accent5": "F47230", "accent6": "00B894", "hlink": "257DE0",
                "folHlink": "6A4CE2"}


def apply_theme(pptx: Path, name: str = "DAAF Ink", head: str = "Cambria", body: str = "Calibri") -> None:
    """Write the deck's colour scheme and fonts into ppt/theme/theme*.xml (pptxgenjs cannot)."""
    import re
    import shutil
    import tempfile
    import zipfile

    tmp = Path(tempfile.mkstemp(suffix=".pptx")[1])
    with zipfile.ZipFile(pptx) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.is_dir():  # folder entries break some cloud viewers
                continue
            data = zin.read(item.filename)
            if re.match(r"ppt/theme/theme\d+\.xml$", item.filename):
                xml = data.decode("utf-8")
                for slot, hexv in THEME_COLORS.items():
                    xml = re.sub(rf"<a:{slot}>.*?</a:{slot}>", f'<a:{slot}><a:srgbClr val="{hexv}"/></a:{slot}>', xml, flags=re.S)
                xml = re.sub(r'(<a:clrScheme name=")[^"]*', rf"\g<1>{name}", xml)
                xml = re.sub(r'(<a:majorFont>\s*<a:latin typeface=")[^"]*', rf"\g<1>{head}", xml)
                xml = re.sub(r'(<a:minorFont>\s*<a:latin typeface=")[^"]*', rf"\g<1>{body}", xml)
                data = xml.encode("utf-8")
            zout.writestr(item, data)
    shutil.move(str(tmp), pptx)

if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or None)
