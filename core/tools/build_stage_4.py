"""Generate the Stage 4 notebook."""

from nb_common import SETUP, code, md, write_notebook

stage4 = [
    md("""
    # DAAF Stage 4 — Independent Sentiment Analysis Engines

    | | |
    |---|---|
    | **Input** | Stage 2 `clean_text`, Stage 3 tokenised tensors, emoji feature extractor and lexicon |
    | **Output** | `Stage_4_Sentiment_Engines/results/{vader,distilbert,emoji}_predictions/`, `validation_metrics/`, `confusion_matrices/`, `training_history/`; models in `Stage_4_Sentiment_Engines/results/models/{vader,distilbert,emoji}/` |
    | **Shared code** | `daaf.vader_branch`, `daaf.bert_branch`, `daaf.emoji_branch`, `daaf.metrics` |

    All three engines output probabilities in the common class order **[Negative, Neutral, Positive]** and are
    aligned by `sample_id`. Model fitting uses the training split; model selection uses the validation split
    (or, for the emoji engine, cross-validation on its own training data — see Engine C). **The test split is not used
    in this stage.**
    """),
    code(SETUP),
    code("""
    from daaf.data_loading import load_clean_splits
    from daaf.metrics import classification_metrics, confusion, plot_confusion_matrix
    OUT = PATHS.stage_output(4)
    for d in ["vader_predictions", "distilbert_predictions", "emoji_predictions", "validation_metrics",
              "confusion_matrices", "training_history", "vader_probability_mapper", "distilbert_model", "emoji_model"]:
        (OUT / d).mkdir(exist_ok=True)
    data = load_clean_splits(("train", "validation"))
    FIT_SPLITS = ["train", "validation"]
    metric_rows, cms = [], {}
    def record(engine, split, y_true, y_pred, note=""):
        m = classification_metrics(y_true, y_pred)
        metric_rows.append({"engine": engine, "split": split, "note": note, **m})
        if m.get("n", 0):
            cms[(engine, split)] = confusion(y_true, y_pred)
        return m
    print({s: len(f) for s, f in data.items()})
    """),
    md("""
    ## 4.1 Engine A — VADER
    Raw scores from NLTK `SentimentIntensityAnalyzer`. Baseline labels use the standard compound thresholds
    (≥ 0.05 Positive, ≤ −0.05 Negative, otherwise Neutral) — documented defaults, not tuned optima.
    Raw VADER scores are **not** probabilities, so a multinomial logistic regression (fitted on the training split
    only) maps `[pos, neg, neu, compound, |compound|, compound²]` to calibrated three-class probabilities.
    """),
    code("""
    from daaf.vader_branch import VaderEngine, VaderProbabilityMapper, vader_outputs, PROB_COLUMNS as VADER_PROBS
    vader = VaderEngine()
    raw = {s: vader.score_many(f["clean_text"].tolist()) for s, f in data.items()}
    mapper = VaderProbabilityMapper.from_config(SEED).fit(raw["train"], data["train"]["label"])   # TRAIN ONLY
    mapper.save(PATHS.models_vader)
    vader_pred = {}
    for s, f in data.items():
        out = vader_outputs(vader, mapper, f["clean_text"].tolist())
        out.insert(0, "sample_id", f["sample_id"].values); out.insert(1, "split", s); out.insert(2, "gold_label", f["label"].values)
        vader_pred[s] = out
        out.to_csv(OUT / "vader_predictions" / f"{s}_vader_predictions.csv", index=False)
        record("VADER (compound thresholds)", s, f["label"], out["vader_threshold_label"], "raw-score baseline")
        record("VADER (mapped probabilities)", s, f["label"], out["vader_predicted_label"], "train-fitted mapper")
    display(vader_pred["validation"].head())
    info = load_json(PATHS.models_vader / "vader_probability_mapper_info.json")
    save_json(info, OUT / "vader_probability_mapper" / "vader_probability_mapper_info.json")
    pd.DataFrame(metric_rows)[["engine", "split", "accuracy", "macro_f1", "weighted_f1"]]
    """),
    code("""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    v = vader_pred["validation"].assign(sentiment=lambda d: d["gold_label"].map(dict(enumerate(CLASS_NAMES))))
    sns.histplot(data=v, x="vader_compound", hue="sentiment", palette=CLASS_PALETTE, bins=40, element="step",
                 stat="density", common_norm=False, hue_order=list(CLASS_NAMES), ax=axes[0])
    axes[0].axvline(0.05, ls="--", c="k"); axes[0].axvline(-0.05, ls="--", c="k")
    axes[0].set_title("VADER compound score by gold label (validation)"); axes[0].set_xlabel("Compound score"); axes[0].set_ylabel("Density")
    grid = pd.DataFrame({"vader_compound": np.linspace(-1, 1, 201)})
    grid["vader_positive"] = grid["vader_compound"].clip(lower=0) * 0.6
    grid["vader_negative"] = (-grid["vader_compound"]).clip(lower=0) * 0.6
    grid["vader_neutral"] = 1 - grid["vader_positive"] - grid["vader_negative"]
    pg = mapper.predict_proba(grid)
    for i, c in enumerate(CLASS_NAMES):
        axes[1].plot(grid["vader_compound"], pg[:, i], label=c, color=CLASS_PALETTE[c])
    axes[1].set_title("Mapped class probability vs compound (illustrative pos/neg split)")
    axes[1].set_xlabel("Compound score"); axes[1].set_ylabel("Probability"); axes[1].legend(title="Class")
    plt.savefig(OUT / "vader_probability_mapper" / "vader_mapping.png"); plt.show()
    """),
    md("""
    ## 4.2 Engine B — DistilBERT fine-tuning
    `distilbert-base-uncased`, AdamW (lr 2e-5, weight decay 0.01, linear schedule with 6 % warm-up), batch 32,
    max length 128, CrossEntropyLoss, ≤ 5 epochs, early stopping on **validation macro F1** (patience 1), seed 42.
    Only the training split is used for gradient updates; the best checkpoint is selected on validation.

    *Execution note:* training on this machine's CPU takes several hours, so it was run with
    `core/tools/train_distilbert.py`, which calls the **same** `train_distilbert()` function. With
    `reuse_existing_checkpoint = true` the cell below loads that checkpoint and its stored history instead of
    retraining; set it to `false` in `core/configs/model_config.json` to retrain inside the notebook.
    """),
    code("""
    import torch
    from daaf.bert_branch import (TokenizedTweetDataset, train_distilbert, DistilBertPredictor, load_tokenizer,
                                  BEST_MODEL_DIRNAME, bert_config, PROB_COLUMNS as BERT_PROBS)
    MI = PATHS.data_model_inputs / "distilbert"
    train_ds = TokenizedTweetDataset.from_file(MI / "train_tokenized.pt")
    val_ds = TokenizedTweetDataset.from_file(MI / "validation_tokenized.pt")
    result = train_distilbert(train_ds, val_ds, progress=print)
    load_tokenizer(MI / "tokenizer").save_pretrained(str(PATHS.models_distilbert / BEST_MODEL_DIRNAME))
    history = pd.DataFrame(result.history)
    history.to_csv(OUT / "training_history" / "distilbert_training_history.csv", index=False)
    print("Best epoch:", result.best_epoch, "| best validation macro F1:", round(result.best_validation_macro_f1, 4),
          "| reused checkpoint:", result.reused_existing, "| training time (h):", round(result.total_seconds / 3600, 2))
    display(history)
    """),
    code("""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    axes[0].plot(history["epoch"], history["train_loss"], "o-", label="Train loss")
    axes[0].plot(history["epoch"], history["validation_loss"], "o-", label="Validation loss")
    axes[0].set_title("DistilBERT loss"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Cross-entropy"); axes[0].legend()
    axes[1].plot(history["epoch"], history["validation_macro_f1"], "o-", label="Validation macro F1")
    axes[1].plot(history["epoch"], history["validation_accuracy"], "o-", label="Validation accuracy")
    axes[1].axvline(result.best_epoch, ls="--", c="grey", label="Selected checkpoint")
    axes[1].set_title("DistilBERT validation metrics"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Score"); axes[1].legend()
    plt.savefig(OUT / "training_history" / "distilbert_training_curves.png"); plt.show()
    """),
    md("Predictions use `DistilBertPredictor` — the same class the frontend uses (eval mode, `torch.inference_mode()`)."),
    code("""
    predictor = DistilBertPredictor()
    print("Inference device:", predictor.device)
    bert_pred = {}
    for s, f in data.items():
        out = predictor.predict(f["clean_text"].tolist(), f["sample_id"].tolist())
        out.insert(1, "split", s); out.insert(2, "gold_label", f["label"].values)
        bert_pred[s] = out
        out.to_csv(OUT / "distilbert_predictions" / f"{s}_distilbert_predictions.csv", index=False)
        record("DistilBERT", s, f["label"], out["bert_predicted_label"], "fine-tuned, best validation epoch")
    display(bert_pred["validation"].head())
    save_json({"model_name": bert_config()["model_name"], "checkpoint": "Stage_4_Sentiment_Engines/results/models/distilbert/best_model",
               "best_epoch": result.best_epoch, "best_validation_macro_f1": result.best_validation_macro_f1,
               "num_parameters": int(sum(p.numel() for p in predictor.model.parameters())),
               "config": bert_config()}, OUT / "distilbert_model" / "distilbert_model_info.json")
    """),
    md("""
    ## 4.3 Engine C — Emoji sentiment classifier
    **Training data.** TweetEval train/validation contain no emojis (Stage 3), so the engine is trained on the
    human-annotated Emoji Sentiment Ranking rows (one row per emoji × class, weighted by the annotated tweet count)
    using the Stage 3 feature extractor (identity + combination counts + lexicon-derived numeric features).

    **Model selection.** Validation-based selection is impossible (no validation sample has emoji evidence), so
    candidates are compared with **5-fold GroupKFold cross-validation grouped by emoji** (an emoji's rows never
    appear in both training and held-out folds), weighted by annotation counts. Primary metric: weighted macro F1;
    secondary: weighted log-loss. Note that the numeric lexicon features of a held-out emoji are derived from the same
    resource, so the CV scores measure how well the classifier generalises the lexicon evidence, not tweet-level accuracy.
    Tweet-level emoji performance is measured once, on the test split, in Stage 6.

    Samples without recognised emojis are **unavailable** (no fabricated prediction, no neutral default).
    """),
    code("""
    from sklearn.base import clone
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, log_loss
    from sklearn.model_selection import GroupKFold
    from daaf.emoji_branch import EmojiSentimentModel, lexicon_training_frame, PROB_COLUMNS as EMOJI_PROBS

    emodel = EmojiSentimentModel.load(PATHS.models_emoji, require_classifier=False)
    etrain = lexicon_training_frame(emodel.lexicon)
    X = emodel.extractor.transform(etrain); y = etrain["label"].to_numpy(); w = etrain["sample_weight"].to_numpy()
    groups = etrain["emoji_group"].to_numpy()
    ECFG = load_config("model")["emoji_classifier"]["candidates"]
    candidates = {}
    for C in ECFG["logistic_regression"]["C"]:
        candidates[f"LogisticRegression(C={C})"] = LogisticRegression(C=C, max_iter=ECFG["logistic_regression"]["max_iter"], random_state=SEED)
    for n in ECFG["random_forest"]["n_estimators"]:
        for leaf in ECFG["random_forest"]["min_samples_leaf"]:
            candidates[f"RandomForest(n={n},leaf={leaf})"] = RandomForestClassifier(n_estimators=n, min_samples_leaf=leaf, random_state=SEED, n_jobs=4)
    for n in ECFG["gradient_boosting"]["n_estimators"]:
        candidates[f"GradientBoosting(n={n})"] = GradientBoostingClassifier(n_estimators=n, learning_rate=ECFG["gradient_boosting"]["learning_rate"][0],
                                                                         max_depth=ECFG["gradient_boosting"]["max_depth"][0], random_state=SEED)
    cv_rows = []
    for name, est in candidates.items():
        f1s, lls = [], []
        for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
            m = clone(est).fit(X[tr], y[tr], sample_weight=w[tr])
            p = m.predict_proba(X[te])
            f1s.append(f1_score(y[te], p.argmax(1), average="macro", sample_weight=w[te]))
            lls.append(log_loss(y[te], p, sample_weight=w[te], labels=[0, 1, 2]))
        cv_rows.append({"candidate": name, "cv_weighted_macro_f1": np.mean(f1s), "cv_macro_f1_std": np.std(f1s),
                        "cv_weighted_log_loss": np.mean(lls)})
    cv_table = pd.DataFrame(cv_rows).sort_values(["cv_weighted_macro_f1", "cv_weighted_log_loss"], ascending=[False, True])
    display(cv_table)
    cv_table.to_csv(OUT / "emoji_model" / "emoji_model_selection_cv.csv", index=False)
    best_name = cv_table.iloc[0]["candidate"]
    emodel.classifier = clone(candidates[best_name]).fit(X, y, sample_weight=w)
    emodel.save_classifier(PATHS.models_emoji, {
        "selected_model": best_name, "selection": "5-fold GroupKFold (by emoji) weighted macro F1",
        "training_data": "Emoji Sentiment Ranking v1.0 annotation rows", "training_rows": int(len(etrain)),
        "training_annotated_occurrences": int(w.sum()), "classes": list(CLASS_NAMES),
        "cv_results": cv_table.to_dict(orient="records")})
    save_json(load_json(PATHS.models_emoji / "emoji_model_info.json"), OUT / "emoji_model" / "emoji_model_info.json")
    print("Selected emoji classifier:", best_name)
    """),
    code("""
    # Sanity check: single-emoji predictions vs. the lexicon's own class distribution (resource data, not TweetEval)
    probe = ["😂", "❤", "😍", "😭", "😊", "😡", "💔", "🙄", "👍🏽", "👨‍👩‍👧", "😍😍😍", "😂😭", "🫠", "no emoji here"]
    probe_out = emodel.predict(probe)
    probe_out["input"] = probe
    display(probe_out[["input", "evidence_status", "recognized_emoji_count", "sentiment_balance"] + EMOJI_PROBS + ["emoji_predicted_label"]].round(3))
    """),
    code("""
    emoji_pred = {}
    for s, f in data.items():
        out = emodel.predict(f["clean_text"].tolist(), f["sample_id"].tolist())
        out.insert(1, "split", s); out.insert(2, "gold_label", f["label"].values)
        emoji_pred[s] = out
        out.to_csv(OUT / "emoji_predictions" / f"{s}_emoji_predictions.csv", index=False)
        av = out["emoji_evidence_available"].astype(bool)
        record("Emoji", s, out.loc[av, "gold_label"], out.loc[av, "emoji_predicted_label"],
               f"{int(av.sum())} samples with usable emoji evidence")
        print(f"{s}: usable emoji evidence in {int(av.sum())} of {len(out)} samples -> branch unavailable for the rest")
    """),
    md("## 4.4 Common output check and evaluation"),
    code("""
    from daaf.data_validation import alignment_report
    for s in FIT_SPLITS:
        rep = alignment_report({"vader": vader_pred[s].rename(columns={"gold_label": "label"}),
                                "distilbert": bert_pred[s].rename(columns={"gold_label": "label"}),
                                "emoji": emoji_pred[s].rename(columns={"gold_label": "label"})}, data[s])
        assert rep["aligned"].all(), rep
        for name, frame, cols in [("vader", vader_pred[s], VADER_PROBS), ("distilbert", bert_pred[s], BERT_PROBS)]:
            p = frame[cols].to_numpy()
            assert np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1), name
            assert set(np.unique(frame[cols].to_numpy().argmax(1))) <= {0, 1, 2}
    print("Outputs aligned by sample_id; all available probability vectors are finite and normalised.")

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUT / "validation_metrics" / "engine_metrics.csv", index=False)
    save_json(metrics.to_dict(orient="records"), OUT / "validation_metrics" / "engine_metrics.json")
    display(metrics[["engine", "split", "note", "n", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
                     "negative_f1", "neutral_f1", "positive_f1"]].round(4))
    """),
    code("""
    keys = [k for k in cms if k[1] == "validation"]
    fig, axes = plt.subplots(1, len(keys), figsize=(4.8 * len(keys), 4))
    for ax, k in zip(np.atleast_1d(axes), keys):
        plot_confusion_matrix(cms[k], f"{k[0]}\\n(validation)", ax=ax)
        cms[k].to_csv(OUT / "confusion_matrices" / f"{k[0].split(' ')[0].lower()}_{'_'.join(k[0].lower().split()[1:]).strip('()') or 'model'}_{k[1]}.csv")
    plt.tight_layout(); plt.savefig(OUT / "confusion_matrices" / "validation_confusion_matrices.png"); plt.show()
    """),
    code("""
    v = metrics[metrics["split"] == "validation"].dropna(subset=["macro_f1"])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    vv = v.melt(id_vars="engine", value_vars=["accuracy", "macro_f1", "weighted_f1"], var_name="metric", value_name="score")
    sns.barplot(data=vv, y="engine", x="score", hue="metric", ax=ax)
    ax.set_title("Individual engine performance (validation)"); ax.set_xlabel("Score"); ax.set_ylabel(""); ax.set_xlim(0, 1)
    plt.savefig(OUT / "validation_metrics" / "engine_comparison_validation.png"); plt.show()
    print(sorted(p.name for p in OUT.iterdir()))
    """),
    md("**Stage 4 complete.** Three real, saved engines with aligned three-class outputs. Stage 5 fuses them."),
]

if __name__ == "__main__":
    print(write_notebook("DAAF_Stage_4_Individual_Branches.ipynb", stage4))
