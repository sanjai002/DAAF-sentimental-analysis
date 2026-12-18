"""Generate the Stage 1-3 notebooks."""

from nb_common import SETUP, code, md, write_notebook

# =========================================================================== #
# STAGE 1
# =========================================================================== #
stage1 = [
    md("""
    # DAAF Stage 1 — Tweet Text Preprocessing
    **Sentiment Analysis Using DAAF (Dynamic Adaptive Aggregation Fusion)**

    | | |
    |---|---|
    | **Input** | Official TweetEval `sentiment` dataset (`cardiffnlp/tweet_eval`, Hugging Face Hub) |
    | **Output** | `Stage_1_Tweet_Preprocessing/results/{train,validation,test}_processed.csv`, `preprocessing_summary.json`, `dataset_manifest.json`, `preprocessing_examples.csv` |
    | **Shared code** | `daaf.data_loading`, `daaf.preprocessing`, `daaf.data_validation` |

    Stage 1 loads the official splits, assigns stable sample IDs and applies minimal social-media
    normalisation: URLs → `http` and user mentions → `@user`. Capitalisation, emojis, hashtags,
    punctuation and elongated words are kept because they carry sentiment. No lowercasing,
    stemming, lemmatisation or stop-word removal is applied.
    """),
    code(SETUP),
    code("""
    from daaf.data_loading import download_tweeteval, raw_manifest
    from daaf.data_validation import validate_split_frame
    from daaf.preprocessing import preprocess_tweet, default_config, describe_changes
    from daaf.emoji_branch import extract_emojis
    import re
    OUT = PATHS.stage_output(1)
    DS = PROJECT["dataset"]
    print("Repository:", DS["repository"], "| configuration:", DS["configuration"])
    """),
    md("## 1.1 Load the official TweetEval splits\n"
       "The first run downloads the data with `load_dataset(\"cardiffnlp/tweet_eval\", \"sentiment\")` and caches it "
       "under `core/data/raw/`; later runs reuse the cache. Stable IDs have the form `train_000001`."),
    code("""
    raw = download_tweeteval()
    manifest = raw_manifest()
    print("Dataset revision (Hub commit):", manifest["revision"].get("sha"))
    print("Label names in the dataset features:", manifest["label_names"])
    counts = pd.DataFrame({"actual": {s: len(f) for s, f in raw.items()}, "expected": DS["expected_counts"]})
    counts["matches_reference"] = counts["actual"] == counts["expected"]
    display(counts)
    display(raw["train"].head())
    print(raw["train"].dtypes)
    """),
    md("## 1.2 Validate structure, labels and IDs"),
    code("""
    validation_rows = [validate_split_frame(raw[s], s, "original_text") for s in DS["splits"]]
    display(pd.DataFrame(validation_rows))
    all_ids = pd.concat([raw[s]["sample_id"] for s in DS["splits"]])
    assert all_ids.is_unique, "sample IDs must be globally unique"
    print("All", len(all_ids), "sample IDs are unique across splits.")
    """),
    md("## 1.3 Apply Stage 1 preprocessing\n"
       f"The rules come from `core/configs/preprocessing_config.json` and are implemented once in "
       "`daaf.preprocessing.preprocess_tweet` (the frontend uses the same function)."),
    code("""
    cfg = default_config()
    print("URL pattern     :", cfg.url_pattern, "->", cfg.url_replacement)
    print("Mention pattern :", cfg.mention_pattern, "->", cfg.mention_replacement)

    processed = {}
    for split in DS["splits"]:
        frame = raw[split].copy()
        frame["processed_text"] = frame["original_text"].map(preprocess_tweet)
        processed[split] = frame[["sample_id", "split", "original_text", "processed_text", "label"]]
    display(processed["train"].head(8))
    """),
    md("## 1.4 Verify the transformations\n"
       "Checks performed on every record:\n"
       "* the only differences between original and processed text are URL/mention replacements "
       "(residual text after removing URL/mention tokens must be identical — this proves case, punctuation, "
       "hashtags and elongations are untouched);\n"
       "* the emoji sequence is identical before and after; hashtags are identical;\n"
       "* labels, IDs and split membership are unchanged."),
    code("""
    url_re, men_re = cfg.regex("url_pattern"), cfg.regex("mention_pattern")
    hashtag_re = re.compile(r"#\\w+")

    def residual(text):
        # remove URL/mention tokens and every literal "http" (the URL placeholder) on both sides
        text = url_re.sub(" ", text)
        text = men_re.sub(" ", text).replace("http", " ")
        text = re.sub(r"@(?=\\s|$)", " ", text)  # '@' left behind by '@http://...'
        return re.sub(r"\\s+", " ", text).strip()

    rows = []
    for split, frame in processed.items():
        o, p = frame["original_text"], frame["processed_text"]
        url_counts = o.map(lambda t: len(url_re.findall(t)))
        mention_counts = o.map(lambda t: len(men_re.findall(t)))
        # TweetEval already anonymises most handles to @user; count only real rewrites.
        rewritten_counts = o.map(lambda t: sum(m != "@user" for m in men_re.findall(t)))
        emoji_same = [extract_emojis(a) == extract_emojis(b) for a, b in zip(o, p)]
        hashtags_same = [hashtag_re.findall(residual(a)) == hashtag_re.findall(residual(b)) for a, b in zip(o, p)]
        residual_same = [residual(a) == residual(b) for a, b in zip(o, p)]
        assert (frame["label"].values == raw[split]["label"].values).all()
        assert (frame["sample_id"].values == raw[split]["sample_id"].values).all()
        rows.append({
            "split": split, "records": len(frame),
            "records_changed": int((o != p).sum()),
            "records_with_url": int((url_counts > 0).sum()), "urls_normalized": int(url_counts.sum()),
            "records_with_mention": int((mention_counts > 0).sum()), "mentions_found": int(mention_counts.sum()),
            "mentions_already_user": int(mention_counts.sum() - rewritten_counts.sum()),
            "mentions_rewritten": int(rewritten_counts.sum()),
            "records_with_emoji": int(sum(bool(extract_emojis(t)) for t in o)),
            "emoji_sequence_preserved": int(sum(emoji_same)),
            "hashtags_preserved": int(sum(hashtags_same)),
            "other_text_unchanged": int(sum(residual_same)),
            "records_removed": 0,
        })
    transform_report = pd.DataFrame(rows)
    display(transform_report)
    assert (transform_report["emoji_sequence_preserved"] == transform_report["records"]).all()
    assert (transform_report["hashtags_preserved"] == transform_report["records"]).all()
    assert (transform_report["other_text_unchanged"] == transform_report["records"]).all()
    print("All Stage 1 transformation checks passed; no record was removed or relabelled.")
    """),
    md("## 1.5 Before-and-after examples\n"
       "A reference example plus real changed records from the training split."),
    code("""
    demo = "@john I LOVE this!!! 😍 https://t.co/xyz"
    print(repr(demo), "->", repr(preprocess_tweet(demo)))

    changed = processed["train"][processed["train"]["original_text"] != processed["train"]["processed_text"]]
    examples = pd.concat([
        pd.DataFrame([{"sample_id": "reference_example", "split": "-", "original_text": demo,
                       "processed_text": preprocess_tweet(demo), "label": None}]),
        changed.sample(min(20, len(changed)), random_state=SEED),
        processed["train"][processed["train"]["original_text"].map(lambda t: bool(extract_emojis(t)))].head(10),
    ], ignore_index=True)
    examples["changes"] = [", ".join(describe_changes(a, b)) or "none" for a, b in
                           zip(examples["original_text"], examples["processed_text"])]
    display(examples.head(15))
    """),
    md("## 1.6 Save Stage 1 outputs"),
    code("""
    for split, frame in processed.items():
        frame.to_csv(OUT / f"{split}_processed.csv", index=False, encoding="utf-8")
    examples.to_csv(OUT / "preprocessing_examples.csv", index=False, encoding="utf-8")

    summary = {
        "stage": 1,
        "description": "URL and mention normalisation; all other content preserved",
        "rules": {"url_pattern": cfg.url_pattern, "url_replacement": cfg.url_replacement,
                  "mention_pattern": cfg.mention_pattern, "mention_replacement": cfg.mention_replacement,
                  "lowercase": False, "remove_emojis": False, "remove_hashtags": False,
                  "remove_punctuation": False, "stemming": False, "lemmatization": False,
                  "stopword_removal": False},
        "per_split": transform_report.to_dict(orient="records"),
        "records_removed": 0,
        "records_modified_total": int(transform_report["records_changed"].sum()),
    }
    save_json(summary, OUT / "preprocessing_summary.json")
    save_json({
        "dataset": manifest,
        "stage_1_files": {s: f"{s}_processed.csv" for s in DS["splits"]},
        "schema": ["sample_id", "split", "original_text", "processed_text", "label"],
        "label_mapping": PROJECT["labels"]["id_to_name"],
        "environment": environment_info(),
    }, OUT / "dataset_manifest.json")
    print(sorted(p.name for p in OUT.iterdir()))
    """),
    md("**Stage 1 complete.** The processed splits keep every record, the original text, labels and stable IDs. "
       "Stage 2 reads these files directly."),
]

# =========================================================================== #
# STAGE 2
# =========================================================================== #
stage2 = [
    md("""
    # DAAF Stage 2 — Data Cleaning and Exploratory Data Analysis

    | | |
    |---|---|
    | **Input** | `Stage_1_Tweet_Preprocessing/results/*_processed.csv` (no new download) |
    | **Output** | `Stage_2_Data_Cleaning_EDA/results/{train,validation,test}_clean.csv`, quality reports, `eda_report.json`, `charts/` |
    | **Shared code** | `daaf.preprocessing.clean_text`, `daaf.data_validation`, `daaf.emoji_branch.extract_emojis` |

    The TweetEval train/validation text contains literal escape sequences left by an earlier export step
    (`\\u2019` = ’, `\\u002c` = comma, `\\\"` = quote); these are decoded first.
    Cleaning is Unicode-safe: HTML entities are decoded, HTML tags removed, text is NFC-normalised (canonical only —
    NFKC is avoided because it rewrites compatibility characters), invisible/control characters are removed
    **except** the zero-width joiner inside emoji sequences, variation selectors, skin-tone modifiers and emoji tags.
    Hashtags, mentions, punctuation, capitalisation and the `http` URL token are preserved.

    **No record is silently removed.** Duplicates and cross-split overlaps are reported and flagged; validation
    and test are never modified. Optional removal of exact duplicate training records is controlled by
    `drop_exact_duplicate_training_records` in `core/configs/preprocessing_config.json` (default: `false`).
    """),
    code(SETUP),
    code("""
    from collections import Counter
    import re, unicodedata
    from daaf.data_loading import load_processed_split
    from daaf.data_validation import validate_split_frame, assert_same_samples, cross_split_overlap
    from daaf.preprocessing import clean_text, default_config, describe_changes
    from daaf.emoji_branch import extract_emojis, canonical_emoji
    OUT = PATHS.stage_output(2)
    CHARTS = OUT / "charts"; CHARTS.mkdir(exist_ok=True)
    SPLITS = PROJECT["dataset"]["splits"]
    S2CFG = load_config("preprocessing")["stage_2"]
    stage1 = {s: load_processed_split(s) for s in SPLITS}
    for s, f in stage1.items():
        validate_split_frame(f, s, "processed_text", PROJECT["dataset"]["expected_counts"][s])
    print({s: len(f) for s, f in stage1.items()})
    """),
    md("## 2.1 Data-quality checks (before cleaning)"),
    code("""
    MOJIBAKE = re.compile(r"(?:Ã.|â€|Â[^\\w\\s]|\\ufffd)")
    HTML_ENTITY = re.compile(r"&(?:[a-zA-Z]+|#\\d+|#x[0-9a-fA-F]+);")
    def quality_row(split, f):
        t = f["processed_text"].astype(str)
        return {
            "split": split, "records": len(f),
            "missing_text": int(f["processed_text"].isna().sum()),
            "empty_text": int((t.str.strip() == "").sum()),
            "missing_label": int(f["label"].isna().sum()),
            "invalid_label": int((~f["label"].isin([0, 1, 2])).sum()),
            "duplicate_text_records": int(t.duplicated(keep="first").sum()),
            "duplicate_text_label_records": int(f.duplicated(["processed_text", "label"]).sum()),
            "texts_with_conflicting_labels": int(f.groupby("processed_text")["label"].nunique().gt(1).sum()),
            "literal_unicode_escapes": int(t.str.contains(r"\\\\u[0-9a-fA-F]{4}").sum()),
            "escaped_quotes": int(t.str.contains('\\\\"', regex=False).sum()),
            "html_entities": int(t.str.contains(HTML_ENTITY).sum()),
            "html_tags": int(t.str.contains(default_config().regex("html_tag_pattern")).sum()),
            "control_or_invisible_chars": int(t.map(lambda x: any(unicodedata.category(c) in ("Cc", "Cf") for c in x)).sum()),
            "possible_mojibake": int(t.str.contains(MOJIBAKE).sum()),
            "wrapped_in_quotes": int(t.str.match(r'^".*"$').sum()),
        }
    quality_before = pd.DataFrame([quality_row(s, f) for s, f in stage1.items()])
    display(quality_before.T)
    """),
    md("## 2.2 Unicode-safe cleaning\n"
       "Surrounding double quotes present in many TweetEval records are part of the source text and are preserved."),
    code("""
    tests = ["Fam 👨\\u200d👩\\u200d👧 &amp; <b>me</b>\\u200b #Blessed 👍🏽 ❤️", "I &lt;3 it&amp;&amp; you   \\tLOL", "@user so goooood!!! http"]
    for t in tests:
        print(repr(t), "->", repr(clean_text(t)))

    cleaned = {}
    for split, f in stage1.items():
        f = f.copy()
        f["clean_text"] = f["processed_text"].map(clean_text)
        f["sentiment"] = f["label"].map(lambda i: CLASS_NAMES[int(i)])
        f["cleaning_changed_text"] = f["clean_text"] != f["processed_text"]
        f["empty_after_cleaning"] = f["clean_text"].str.len() == 0
        # emoji preservation check
        f["emoji_preserved"] = [extract_emojis(a) == extract_emojis(b) for a, b in zip(f["processed_text"], f["clean_text"])]
        cleaned[split] = f
    for s, f in cleaned.items():
        print(f"{s:10s} changed={f['cleaning_changed_text'].sum():5d} empty={f['empty_after_cleaning'].sum()} "
              f"emoji_preserved={f['emoji_preserved'].mean():.4%}")
    """),
    md("Records whose emoji list differs after cleaning are inspected below (expected: only cases where an HTML "
       "entity *decoded* into an emoji, i.e. cleaning revealed an emoji)."),
    code("""
    diff = pd.concat([f[~f["emoji_preserved"]] for f in cleaned.values()])
    print("records with emoji-list changes:", len(diff))
    display(diff[["sample_id", "processed_text", "clean_text"]].head(10))
    """),
    md("## 2.3 Duplicate and cross-split overlap analysis\n"
       "Duplicates are **flagged**, not deleted."),
    code("""
    dup_rows = []
    for split, f in cleaned.items():
        g = f.groupby("clean_text")
        f["duplicate_group_size"] = g["sample_id"].transform("size")
        f["is_duplicate_text"] = f["duplicate_group_size"] > 1
        f["is_first_occurrence"] = ~f["clean_text"].duplicated(keep="first")
        conflicting = g["label"].nunique()
        f["has_conflicting_duplicate_label"] = f["clean_text"].map(conflicting) > 1
        dup_rows.append({
            "split": split, "records": len(f),
            "records_in_duplicate_groups": int(f["is_duplicate_text"].sum()),
            "duplicate_groups": int((g.size() > 1).sum()),
            "redundant_copies": int((~f["is_first_occurrence"]).sum()),
            "exact_text_label_redundant_copies": int(f.duplicated(["clean_text", "label"]).sum()),
            "groups_with_conflicting_labels": int((conflicting > 1).sum()),
            "records_with_conflicting_labels": int(f["has_conflicting_duplicate_label"].sum()),
        })
    duplicate_analysis = pd.DataFrame(dup_rows)
    display(duplicate_analysis)

    overlap = cross_split_overlap({s: cleaned[s] for s in SPLITS}, "clean_text")
    display(overlap)
    texts = {s: set(cleaned[s]["clean_text"]) for s in SPLITS}
    for s in SPLITS:
        others = set().union(*(texts[o] for o in SPLITS if o != s))
        cleaned[s]["appears_in_other_split"] = cleaned[s]["clean_text"].isin(others)
    """),
    md("### Optional training-set deduplication (configurable, default off)"),
    code("""
    removed_records = []
    if S2CFG.get("drop_exact_duplicate_training_records"):
        tr = cleaned["train"]
        mask = tr.duplicated(["clean_text", "label"], keep="first")
        removed_records = tr.loc[mask, "sample_id"].tolist()
        cleaned["train"] = tr.loc[~mask].reset_index(drop=True)
    if S2CFG.get("drop_empty_after_cleaning"):
        for s in ("train",):
            m = cleaned[s]["empty_after_cleaning"]
            removed_records += cleaned[s].loc[m, "sample_id"].tolist()
            cleaned[s] = cleaned[s].loc[~m].reset_index(drop=True)
    print("Records removed by optional rules:", len(removed_records))
    """),
    md("## 2.4 Validation: IDs, labels and splits are preserved"),
    code("""
    for s in ("validation", "test"):
        assert_same_samples(stage1[s], cleaned[s], f"{s} (official, never modified)")
    if not removed_records:
        assert_same_samples(stage1["train"], cleaned["train"], "train")
    for s, f in cleaned.items():
        validate_split_frame(f, s, "clean_text")
        merged = f.merge(stage1[s][["sample_id", "label", "split", "original_text"]], on="sample_id", suffixes=("", "_s1"))
        assert (merged["label"] == merged["label_s1"]).all() and (merged["split"] == merged["split_s1"]).all()
        assert (merged["original_text"] == merged["original_text_s1"]).all()
    quality_after = pd.DataFrame([quality_row(s, f.assign(processed_text=f["clean_text"])) for s, f in cleaned.items()])
    display(quality_after[["split", "records", "empty_text", "literal_unicode_escapes", "escaped_quotes", "html_entities", "html_tags", "control_or_invisible_chars"]])
    print("Stage 2 integrity checks passed.")
    """),
    md("## 2.5 Exploratory data analysis"),
    code("""
    def savefig(name):
        plt.savefig(CHARTS / f"{name}.png"); plt.show()

    # 1-3. Split and class distribution
    label_distribution = (pd.concat(cleaned.values()).groupby(["split", "sentiment"]).size()
                          .rename("count").reset_index())
    label_distribution["percentage"] = label_distribution.groupby("split")["count"].transform(lambda c: 100 * c / c.sum())
    display(label_distribution.pivot(index="sentiment", columns="split", values="count"))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    split_sizes = pd.Series({s: len(cleaned[s]) for s in SPLITS})
    split_sizes.plot(kind="bar", ax=axes[0], color="#34495e", rot=0)
    axes[0].set_title("Records per official split"); axes[0].set_xlabel("Split"); axes[0].set_ylabel("Records")
    for i, v in enumerate(split_sizes): axes[0].text(i, v, f"{v:,}", ha="center", va="bottom")
    sns.barplot(data=label_distribution, x="split", y="percentage", hue="sentiment", palette=CLASS_PALETTE,
                hue_order=list(CLASS_NAMES), order=SPLITS, ax=axes[1])
    axes[1].set_title("Sentiment class share per split"); axes[1].set_xlabel("Split"); axes[1].set_ylabel("% of split")
    axes[1].legend(title="Sentiment")
    savefig("01_split_and_class_distribution")
    """),
    code("""
    # 4-5. Character and token length distributions (whitespace tokens)
    all_clean = pd.concat(cleaned.values(), ignore_index=True)
    all_clean["char_length"] = all_clean["clean_text"].str.len()
    all_clean["token_length"] = all_clean["clean_text"].str.split().str.len()
    text_length_statistics = (all_clean.groupby(["split", "sentiment"])[["char_length", "token_length"]]
                              .describe(percentiles=[.5, .95]).round(2))
    text_length_statistics.columns = ["_".join(c) for c in text_length_statistics.columns]
    text_length_statistics = text_length_statistics.reset_index()
    display(text_length_statistics)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    sns.histplot(data=all_clean, x="char_length", hue="sentiment", palette=CLASS_PALETTE, bins=50, element="step",
                 stat="density", common_norm=False, hue_order=list(CLASS_NAMES), ax=axes[0])
    axes[0].set_title("Character length by sentiment"); axes[0].set_xlabel("Characters"); axes[0].set_ylabel("Density")
    sns.boxplot(data=all_clean, x="split", y="token_length", hue="sentiment", palette=CLASS_PALETTE,
                hue_order=list(CLASS_NAMES), order=SPLITS, ax=axes[1], fliersize=1)
    axes[1].set_title("Whitespace-token length by split and sentiment"); axes[1].set_xlabel("Split"); axes[1].set_ylabel("Tokens")
    savefig("02_text_length_distributions")
    """),
    code("""
    # 6-7. Vocabulary (lower-cased for counting only; the data itself is not lower-cased)
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    WORD = re.compile(r"[a-z][a-z']+")
    train = cleaned["train"]
    def words(t): return [w for w in WORD.findall(t.lower()) if w not in ENGLISH_STOP_WORDS and w not in {"user", "http"}]
    vocab = Counter(w for t in train["clean_text"] for w in words(t))
    top_vocab = pd.DataFrame(vocab.most_common(25), columns=["word", "count"])
    class_counts = {c: Counter(w for t in train.loc[train["sentiment"] == c, "clean_text"] for w in words(t)) for c in CLASS_NAMES}
    totals = {c: sum(v.values()) for c, v in class_counts.items()}
    rows = []
    for c in CLASS_NAMES:   # smoothed log-odds of class vs rest
        rest = Counter(); [rest.update(class_counts[o]) for o in CLASS_NAMES if o != c]
        rest_total = sum(rest.values())
        scores = {w: np.log((n + 1) / (totals[c] + 1)) - np.log((rest[w] + 1) / (rest_total + 1))
                  for w, n in class_counts[c].items() if n >= 30}
        for w, s in sorted(scores.items(), key=lambda kv: -kv[1])[:15]:
            rows.append({"sentiment": c, "word": w, "log_odds_vs_rest": s, "count": class_counts[c][w]})
    class_vocab = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    sns.barplot(data=top_vocab, y="word", x="count", color="#34495e", ax=axes[0])
    axes[0].set_title("Most frequent words (train)"); axes[0].set_xlabel("Count"); axes[0].set_ylabel("")
    for ax, c in zip(axes[1:], CLASS_NAMES):
        d = class_vocab[class_vocab["sentiment"] == c]
        sns.barplot(data=d, y="word", x="log_odds_vs_rest", color=CLASS_PALETTE[c], ax=ax)
        ax.set_title(f"{c}-specific words"); ax.set_xlabel("Log-odds vs other classes"); ax.set_ylabel("")
    savefig("03_vocabulary")
    """),
    code("""
    # 8-9. Emoji and hashtag frequency
    all_clean["emojis"] = all_clean["clean_text"].map(extract_emojis)
    all_clean["has_emoji"] = all_clean["emojis"].str.len() > 0
    emoji_counter = Counter(canonical_emoji(e) for lst in all_clean.loc[all_clean["split"] == "train", "emojis"] for e in lst)
    top_emoji = pd.DataFrame(emoji_counter.most_common(25), columns=["emoji", "count"])
    hashtags = Counter(h.lower() for t in train["clean_text"] for h in re.findall(r"#\\w+", t))
    top_hashtags = pd.DataFrame(hashtags.most_common(20), columns=["hashtag", "count"])
    emoji_share = all_clean.groupby(["split", "sentiment"])["has_emoji"].mean().mul(100).rename("pct_with_emoji").reset_index()
    display(emoji_share.pivot(index="sentiment", columns="split", values="pct_with_emoji").round(2))
    print("Top emojis:", " ".join(f"{e}({c})" for e, c in emoji_counter.most_common(25)))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].bar(range(len(top_emoji)), top_emoji["count"], color="#f39c12")
    axes[0].set_xticks(range(len(top_emoji)))
    axes[0].set_xticklabels([f"U+{ord(e[0]):X}" for e in top_emoji["emoji"]], rotation=90, fontsize=7)
    axes[0].set_title("25 most frequent emojis (train, code points)"); axes[0].set_ylabel("Occurrences"); axes[0].set_xlabel("Emoji")
    sns.barplot(data=emoji_share, x="split", y="pct_with_emoji", hue="sentiment", palette=CLASS_PALETTE,
                hue_order=list(CLASS_NAMES), order=SPLITS, ax=axes[1])
    axes[1].set_title("Share of tweets containing emojis"); axes[1].set_ylabel("% of tweets"); axes[1].set_xlabel("Split")
    sns.barplot(data=top_hashtags, y="hashtag", x="count", color="#2980b9", ax=axes[2])
    axes[2].set_title("Most frequent hashtags (train)"); axes[2].set_xlabel("Count"); axes[2].set_ylabel("")
    savefig("04_emoji_and_hashtag_frequency")
    """),
    code("""
    # 10-12. Missing data, duplicates, cross-split overlap
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.2))
    miss = quality_before.set_index("split")[["missing_text", "empty_text", "missing_label", "invalid_label"]]
    miss.plot(kind="bar", ax=axes[0], rot=0)
    axes[0].set_title("Missing / invalid values (all zero means none)"); axes[0].set_ylabel("Records"); axes[0].set_xlabel("Split")
    duplicate_analysis.set_index("split")[["records_in_duplicate_groups", "redundant_copies", "records_with_conflicting_labels"]] \\
        .plot(kind="bar", ax=axes[1], rot=0)
    axes[1].set_title("Duplicate analysis (cleaned text)"); axes[1].set_ylabel("Records"); axes[1].set_xlabel("Split")
    ov = overlap.assign(pair=overlap["split_a"] + " ∩ " + overlap["split_b"]).set_index("pair")
    ov[["shared_unique_texts", "shared_texts_with_conflicting_labels"]].plot(kind="bar", ax=axes[2], rot=0)
    axes[2].set_title("Cross-split exact-text overlap"); axes[2].set_ylabel("Unique texts"); axes[2].set_xlabel("")
    savefig("05_missing_duplicates_overlap")
    """),
    code("""
    # 13. Original vs cleaned examples
    changed = all_clean[all_clean["clean_text"] != all_clean["original_text"]]
    cleaning_examples = changed.sample(min(25, len(changed)), random_state=SEED)[["sample_id", "original_text", "processed_text", "clean_text"]]
    cleaning_examples["changes"] = [", ".join(describe_changes(a, b)) for a, b in zip(cleaning_examples["original_text"], cleaning_examples["clean_text"])]
    display(cleaning_examples.head(12))
    """),
    md("## 2.6 Save Stage 2 outputs"),
    code("""
    COLUMNS = ["sample_id", "split", "original_text", "processed_text", "clean_text", "label", "sentiment",
               "cleaning_changed_text", "empty_after_cleaning", "is_duplicate_text", "duplicate_group_size",
               "is_first_occurrence", "has_conflicting_duplicate_label", "appears_in_other_split"]
    for s, f in cleaned.items():
        f[COLUMNS].to_csv(OUT / f"{s}_clean.csv", index=False, encoding="utf-8")

    cleaning_summary = pd.DataFrame([{
        "split": s, "records_in": len(stage1[s]), "records_out": len(cleaned[s]),
        "records_removed": len(stage1[s]) - len(cleaned[s]),
        "texts_changed_by_cleaning": int(cleaned[s]["cleaning_changed_text"].sum()),
        "empty_after_cleaning": int(cleaned[s]["empty_after_cleaning"].sum()),
        "emoji_lists_preserved_pct": float(cleaned[s]["emoji_preserved"].mean() * 100),
    } for s in SPLITS])
    display(cleaning_summary)
    cleaning_summary.to_csv(OUT / "cleaning_summary.csv", index=False)
    label_distribution.to_csv(OUT / "label_distribution.csv", index=False)
    text_length_statistics.to_csv(OUT / "text_length_statistics.csv", index=False)
    duplicate_analysis.to_csv(OUT / "duplicate_analysis.csv", index=False)
    overlap.to_csv(OUT / "cross_split_overlap_report.csv", index=False)
    cleaning_examples.to_csv(OUT / "cleaning_examples.csv", index=False)
    pd.concat([quality_before.assign(stage="before_cleaning"), quality_after.assign(stage="after_cleaning")]) \\
        .to_csv(OUT / "data_quality_checks.csv", index=False)

    eda_report = {
        "stage": 2,
        "cleaning_rules": S2CFG,
        "records_removed": len(removed_records), "removed_sample_ids": removed_records,
        "split_sizes": {s: len(cleaned[s]) for s in SPLITS},
        "label_distribution": label_distribution.to_dict(orient="records"),
        "quality_before": quality_before.to_dict(orient="records"),
        "duplicates": duplicate_analysis.to_dict(orient="records"),
        "cross_split_overlap": overlap.to_dict(orient="records"),
        "emoji_share_pct": emoji_share.to_dict(orient="records"),
        "top_emojis": top_emoji.to_dict(orient="records"),
        "top_hashtags": top_hashtags.to_dict(orient="records"),
        "top_words": top_vocab.to_dict(orient="records"),
        "class_specific_words": class_vocab.to_dict(orient="records"),
        "charts": sorted(p.name for p in CHARTS.iterdir()),
    }
    save_json(eda_report, OUT / "eda_report.json")
    print(sorted(p.name for p in OUT.iterdir()))
    """),
    md("**Stage 2 complete.** All records, labels, IDs and splits are preserved; duplicates and overlaps are flagged. "
       "`clean_text` is the model input used by every engine in later stages."),
]

# =========================================================================== #
# STAGE 3
# =========================================================================== #
stage3 = [
    md("""
    # DAAF Stage 3 — Model Input Preparation and Feature Engineering

    | | |
    |---|---|
    | **Input** | `Stage_2_Data_Cleaning_EDA/results/*_clean.csv` (`clean_text`), Emoji Sentiment Ranking v1.0 |
    | **Output** | VADER inputs, DistilBERT tokenised tensors + tokenizer, emoji evidence/feature matrices, fitted emoji feature extractor, lexicon, manifests, alignment report |
    | **Shared code** | `daaf.bert_branch`, `daaf.emoji_branch`, `daaf.data_validation` |

    Three independent input streams are prepared. No final model is trained here; the only fitted object is the
    emoji feature extractor (vocabulary and scaler), fitted **on the training split only**.

    Large artefacts are written once: tokenised tensors and sparse feature matrices to `Stage_3_Model_Input_Preparation/results/model_inputs/`, the
    fitted emoji feature extractor to `Stage_4_Sentiment_Engines/results/models/emoji/`. `Stage_3_Model_Input_Preparation/results/` holds the reports and manifests.
    """),
    code(SETUP),
    code("""
    import torch
    from scipy import sparse
    from daaf.data_loading import load_clean_splits
    from daaf.data_validation import alignment_report
    from daaf.bert_branch import (bert_config, load_tokenizer, tokenize_texts, TokenizedTweetDataset,
                                  make_dataloader, get_device)
    from daaf.emoji_branch import (EmojiLexicon, EmojiFeatureExtractor, EmojiSentimentModel, evidence_frame,
                                   NUMERIC_EVIDENCE_COLUMNS)
    OUT = PATHS.stage_output(3)
    MI = PATHS.data_model_inputs
    SPLITS = PROJECT["dataset"]["splits"]
    clean = load_clean_splits()
    print({s: len(f) for s, f in clean.items()}, "| device available:", get_device())
    """),
    md("## A. VADER input preparation\nVADER receives `clean_text` unchanged (case, punctuation, emojis, elongations kept)."),
    code("""
    (OUT / "vader_inputs").mkdir(exist_ok=True)
    vader_inputs = {}
    for s, f in clean.items():
        v = f[["sample_id", "split", "label", "clean_text"]].rename(columns={"clean_text": "text"})
        v["char_length"] = v["text"].str.len()
        v["has_uppercase_word"] = v["text"].str.contains(r"\\b[A-Z]{2,}\\b")
        v["has_exclamation"] = v["text"].str.contains("!")
        v.to_csv(OUT / "vader_inputs" / f"{s}_vader_input.csv", index=False, encoding="utf-8")
        vader_inputs[s] = v
    display(vader_inputs["train"].head())
    """),
    md("## B. DistilBERT tokenisation\nConfiguration from `core/configs/model_config.json`."),
    code("""
    BCFG = bert_config()
    display(pd.Series({k: BCFG[k] for k in ["model_name", "max_length", "batch_size", "num_labels", "padding", "truncation"]}, name="value").to_frame())
    tokenizer = load_tokenizer(BCFG["model_name"])
    BERT_DIR = MI / "distilbert"; BERT_DIR.mkdir(parents=True, exist_ok=True)
    tok_rows, datasets = [], {}
    for s, f in clean.items():
        enc = tokenize_texts(tokenizer, f["clean_text"].tolist(), BCFG["max_length"], padding="max_length")
        payload = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                   "labels": torch.tensor(f["label"].to_numpy(), dtype=torch.long),
                   "sample_ids": f["sample_id"].tolist()}
        torch.save(payload, BERT_DIR / f"{s}_tokenized.pt")
        datasets[s] = TokenizedTweetDataset(payload["input_ids"], payload["attention_mask"], payload["labels"], payload["sample_ids"])
        full_len = np.array([len(x) for x in tokenizer(f["clean_text"].tolist(), truncation=False)["input_ids"]])
        tok_rows.append({"split": s, "records": len(f), "input_ids_shape": tuple(enc["input_ids"].shape),
                         "mean_tokens": full_len.mean(), "p95_tokens": np.percentile(full_len, 95),
                         "max_tokens": int(full_len.max()), "truncated_records": int((full_len > BCFG["max_length"]).sum()),
                         "unk_token_rate": float((enc["input_ids"] == tokenizer.unk_token_id).sum() / enc["attention_mask"].sum())})
    token_stats = pd.DataFrame(tok_rows); display(token_stats)
    tokenizer.save_pretrained(str(BERT_DIR / "tokenizer"))
    save_json({**BCFG, "tokenizer_dir": "Stage_3_Model_Input_Preparation/results/model_inputs/distilbert/tokenizer",
               "tensor_files": {s: f"Stage_3_Model_Input_Preparation/results/model_inputs/distilbert/{s}_tokenized.pt" for s in SPLITS},
               "token_statistics": token_stats.astype({"input_ids_shape": str}).to_dict(orient="records")},
              OUT / "distilbert_input_config.json")
    """),
    code("""
    loader = make_dataloader(datasets["train"], BCFG["batch_size"], shuffle=True, seed=SEED)
    batch = next(iter(loader))
    print("Batch tensors (after trimming all-padding columns):", {k: tuple(v.shape) for k, v in batch.items()})
    first = batch["index"][0].item()
    print("Sample:", datasets["train"].sample_ids[first], "| label:", CLASS_NAMES[batch["labels"][0].item()])
    print(tokenizer.convert_ids_to_tokens(batch["input_ids"][0][batch["attention_mask"][0].bool()].tolist()))
    """),
    md("""
    ## C. Emoji resource and feature engineering

    **Resource:** Emoji Sentiment Ranking v1.0 — P. Kralj Novak, J. Smailović, B. Sluban, I. Mozetič,
    *Sentiment of Emojis*, PLoS ONE 10(12): e0144296 (2015). Distributed by CLARIN.SI (hdl 11356/1048) under
    **CC BY-SA 4.0**. Original format: per emoji, the number of occurrences in tweets labelled negative / neutral /
    positive by human annotators. Transformation (as in the paper): Laplace-smoothed class probabilities
    `p_c = (N_c + 1) / (N + 3)` and sentiment score `s = p_pos − p_neg`.
    """),
    code("""
    import hashlib
    ECFG = load_config("emoji")
    lex_path = PATHS.emoji_resource_dir / ECFG["resource"]["file"]
    sha = hashlib.sha256(lex_path.read_bytes()).hexdigest()
    assert sha == ECFG["resource"]["sha256"], "Emoji resource checksum mismatch"
    lexicon = EmojiLexicon.from_project()
    print("Lexicon entries:", len(lexicon), "| sha256 verified")
    lex_table = lexicon.table[["Emoji", "Unicode codepoint", "Unicode name", "Occurrences", "Negative", "Neutral",
                               "Positive", "p_negative", "p_neutral", "p_positive", "sentiment_score"]]
    lex_table.to_csv(OUT / "emoji_lexicon_processed.csv", index=False, encoding="utf-8")
    display(lex_table.head(10))
    save_json({**ECFG["resource"], "entries": len(lexicon), "sha256_verified": sha,
               "transformation": "p_c = (N_c + s) / (N + 3s), s = laplace_smoothing; score = p_pos - p_neg",
               "lookup_order": ["exact sequence", "canonical (variation selectors and skin tones removed)",
                                "ZWJ sequence -> mean of recognised components"],
               "lexicon_settings": ECFG["lexicon"]}, OUT / "emoji_resource_manifest.json")
    """),
    code("""
    EM_DIR = MI / "emoji"; EM_DIR.mkdir(parents=True, exist_ok=True)
    (OUT / "emoji_features").mkdir(exist_ok=True)
    evidence = {}
    for s, f in clean.items():
        ev = evidence_frame(f["clean_text"].tolist(), lexicon, f["sample_id"].tolist())
        ev.insert(1, "split", s); ev.insert(2, "label", f["label"].to_numpy())
        ev.to_csv(OUT / "emoji_features" / f"{s}_emoji_evidence.csv", index=False, encoding="utf-8")
        evidence[s] = ev

    status = pd.concat([e.groupby("evidence_status").size().rename(s) for s, e in evidence.items()], axis=1).fillna(0).astype(int)
    status = status.astype(float)
    status.loc["available_pct"] = (status.loc["available"] / status.sum() * 100).round(2)
    display(status)
    by_label = pd.concat([evidence["train"], evidence["validation"]]).groupby(["split", "label", "evidence_status"]).size().unstack(fill_value=0)
    display(by_label)   # train/validation only: test labels are not inspected before Stage 6
    """),
    md("""
    ### Missing emoji evidence
    * `no_emoji` — the text contains no emoji: this is **absence of evidence**, not neutral emoji sentiment.
    * `unrecognized_only` — emojis are present but none is covered by the lexicon (reported separately).
    * `available` — at least one recognised emoji: the emoji branch can predict.

    The emoji branch is marked unavailable for the first two statuses and receives zero fusion weight.
    """),
    md("""
    ### Emoji-engine training data — important finding
    The table above shows that the official TweetEval **train and validation splits contain no emoji characters**
    (Stage 2 found zero non-ASCII characters in them: emojis were removed from the 2013–2016 SemEval source data).
    Only the 2017 test split contains emojis. Because the test split must never be used for training or tuning,
    the emoji engine cannot be trained on TweetEval.

    **Decision (documented in `Stage_4_Sentiment_Engines/Stage_4_Documentation.md`):** the emoji engine is trained on the human annotations
    contained in the Emoji Sentiment Ranking resource itself. For every emoji and class, one weighted training row
    is created (weight = number of human-annotated tweets with that emoji and label; 156,941 annotated emoji occurrences, 969 emojis).
    Features are computed with exactly the same code as at inference time. TweetEval test data is used only for the
    final evaluation in Stage 6.
    """),
    code("""
    from daaf.emoji_branch import lexicon_training_frame
    emoji_train = lexicon_training_frame(lexicon)
    print("Emoji training rows:", len(emoji_train), "| distinct emojis:", emoji_train["emoji_group"].nunique(),
          "| annotated tweet occurrences:", int(emoji_train["sample_weight"].sum()))
    print(emoji_train.groupby("label")["sample_weight"].sum().rename(index=dict(enumerate(CLASS_NAMES))))
    emoji_train.to_csv(OUT / "emoji_features" / "emoji_engine_training_rows.csv", index=False, encoding="utf-8")

    extractor = EmojiFeatureExtractor.from_config().fit(emoji_train)    # fitted on the engine's TRAINING data only
    model = EmojiSentimentModel(lexicon, extractor)
    model.save_extractor(PATHS.models_emoji)
    feature_names = extractor.feature_names
    print("Feature dimension:", len(feature_names), "| identity/pair features:", len(extractor.vectorizer.vocabulary_))
    sparse.save_npz(EM_DIR / "emoji_engine_training_features.npz", extractor.transform(emoji_train))
    mats = {}
    for s, ev in evidence.items():
        m = extractor.transform(ev)
        sparse.save_npz(EM_DIR / f"{s}_emoji_features.npz", m)
        ev[["sample_id", "split", "label", "emoji_evidence_available", "evidence_status"]].to_csv(
            EM_DIR / f"{s}_emoji_feature_index.csv", index=False)
        mats[s] = m
        print(f"{s:10s} matrix {m.shape}, rows with usable evidence={int(ev['emoji_evidence_available'].sum())}")
    pd.Series(feature_names, name="feature").to_csv(OUT / "emoji_features" / "emoji_feature_names.csv", index=False)
    """),
    code("""
    # Label-free overview (test-set labels are not inspected before Stage 6)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
    sns.histplot(lexicon.table["sentiment_score"], bins=40, color="#f39c12", ax=axes[0])
    axes[0].axvline(lexicon.positive_threshold, ls="--", color="#27ae60"); axes[0].axvline(lexicon.negative_threshold, ls="--", color="#c0392b")
    axes[0].set_title("Emoji Sentiment Ranking: score distribution"); axes[0].set_xlabel("Sentiment score (p_pos − p_neg)"); axes[0].set_ylabel("Emojis")
    rec = pd.concat(evidence.values()); rec = rec[rec["emoji_count"] > 0]
    sns.histplot(data=rec, x="recognized_emoji_count", hue="split", discrete=True, multiple="dodge", ax=axes[1], binrange=(0, 8))
    axes[1].set_title("Recognised emojis per emoji-bearing tweet"); axes[1].set_xlabel("Recognised emoji count"); axes[1].set_ylabel("Tweets")
    status.drop(index="available_pct").T.plot(kind="bar", stacked=True, ax=axes[2], rot=0, color=["#27ae60", "#bdc3c7", "#e67e22"])
    axes[2].set_title("Emoji evidence status per split"); axes[2].set_xlabel("Split"); axes[2].set_ylabel("Tweets")
    plt.savefig(OUT / "emoji_evidence_overview.png"); plt.show()
    """),
    md("## F. Cross-branch alignment (by sample ID, not row position)"),
    code("""
    align_rows = []
    for s in SPLITS:
        bert_frame = pd.DataFrame({"sample_id": datasets[s].sample_ids, "label": datasets[s].labels.numpy()})
        rep = alignment_report({"vader": vader_inputs[s], "distilbert": bert_frame, "emoji": evidence[s]}, clean[s])
        rep.insert(0, "split", s); align_rows.append(rep)
    alignment = pd.concat(align_rows, ignore_index=True)
    display(alignment)
    assert alignment["aligned"].all(), "branch inputs are not aligned"
    alignment.to_csv(OUT / "data_alignment_report.csv", index=False)
    print("All three input streams are aligned on sample_id, split and label.")
    """),
    code("""
    feature_config = {
        "stage": 3,
        "text_column": "clean_text",
        "vader": {"input_files": {s: f"Stage_3_Model_Input_Preparation/results/vader_inputs/{s}_vader_input.csv" for s in SPLITS}},
        "distilbert": {k: BCFG[k] for k in ["model_name", "max_length", "batch_size", "padding", "truncation"]},
        "emoji": {"features": ECFG["features"], "numeric_features": NUMERIC_EVIDENCE_COLUMNS,
                  "feature_dimension": len(feature_names),
                  "extractor_fitted_on": "Emoji Sentiment Ranking annotation rows (TweetEval train/validation contain no emojis)",
                  "training_rows": len(emoji_train), "training_annotated_occurrences": int(emoji_train["sample_weight"].sum()),
                  "extractor_file": "Stage_4_Sentiment_Engines/results/models/emoji/emoji_feature_extractor.joblib",
                  "matrix_files": {s: f"Stage_3_Model_Input_Preparation/results/model_inputs/emoji/{s}_emoji_features.npz" for s in SPLITS},
                  "availability_rule": ECFG["availability_rule"],
                  "evidence_status_counts": status.drop(index="available_pct").to_dict()},
    }
    save_json(feature_config, OUT / "feature_config.json")
    print(sorted(p.name for p in OUT.iterdir()))
    """),
    md("**Stage 3 complete.** VADER inputs, DistilBERT tensors and emoji features are prepared and aligned by sample ID."),
]

if __name__ == "__main__":
    for name, cells in [("DAAF_Stage_1_Tweet_Preprocessing.ipynb", stage1),
                        ("DAAF_Stage_2_Data_Cleaning_EDA.ipynb", stage2),
                        ("DAAF_Stage_3_Model_Input_Preparation.ipynb", stage3)]:
        print(write_notebook(name, cells))
