"""Generate the Stage 6 notebook."""

from nb_common import SETUP, code, md, write_notebook

stage6 = [
    md("""
    # DAAF Stage 6 — Final Evaluation, Integration and Web Application

    | | |
    |---|---|
    | **Input** | Frozen artefacts: VADER mapper, DistilBERT checkpoint, emoji extractor + classifier, `Stage_5_DAAF_Fusion/results/models/fuzzy_system/*_frozen.json`; Stage 2 test split |
    | **Output** | `Stage_6_Evaluation_and_App/results/*` (test predictions, metrics, calibration, error analysis, runtime, figures), `Stage_6_Evaluation_and_App/results/PERFORMANCE_REPORT.md` |
    | **Shared code** | `daaf.inference.DAAFInference` — the **same class used by the Streamlit app** |

    The official test split is used here for the first and only time. Nothing evaluated in this notebook is used
    to change a checkpoint, mapping, threshold, membership function, rule or fusion parameter.
    **Macro F1 is the primary metric.**
    """),
    code(SETUP),
    code("""
    import time, psutil, torch
    from daaf.config import BRANCHES
    from daaf.data_loading import load_clean_split
    from daaf.inference import DAAFInference
    from daaf.preprocessing import prepare_text
    from daaf.fusion import branch_tensors, validate_probabilities, fuse_equal, fuse_with_weights, fuse_confidence, DAAFFusion
    from daaf.metrics import (classification_metrics, metrics_table, confusion, plot_confusion_matrix, calibration_summary,
                              reliability_bins)
    OUT = PATHS.stage_output(6); FIG = OUT / "figures"; FIG.mkdir(exist_ok=True)
    proc = psutil.Process()
    mem0 = proc.memory_info().rss / 2**20
    t0 = time.perf_counter()
    engine = DAAFInference()
    load_seconds = time.perf_counter() - t0
    mem_loaded = proc.memory_info().rss / 2**20
    print(f"All engines loaded in {load_seconds:.1f}s on {engine.load_report.device}; components: "
          f"{ {k: round(v, 2) for k, v in engine.load_report.components.items()} }")
    FROZEN = engine.fusion.fusion_config
    print("Frozen DAAF configuration:", {k: FROZEN[k] for k in ["fuzzy_variant", "reliability_exponent", "branch_priors", "frozen"]})
    """),
    md("## 6.1 Test-set inference with the shared pipeline"),
    code("""
    test = load_clean_split("test")
    # Serving-time preprocessing must reproduce the Stage 1+2 output exactly
    served = test["original_text"].map(prepare_text)
    mismatch = int((served != test["clean_text"]).sum())
    print("Records where serving-time preprocessing differs from Stage 2 output:", mismatch)
    assert mismatch == 0

    t = time.perf_counter()
    timings = {}
    frame = engine.branch_frame(test["clean_text"].tolist(), test["sample_id"].tolist(), timings)
    fused = engine.fusion.fuse_frame(frame)
    batch_seconds = time.perf_counter() - t
    frame["gold_label"] = test["label"].to_numpy()
    y = frame["gold_label"].to_numpy()
    probs, avail = branch_tensors(frame); probs = validate_probabilities(probs, avail)
    print(f"Test inference for {len(test)} tweets: {batch_seconds:.1f}s ({1000 * batch_seconds / len(test):.2f} ms/tweet); "
          f"branch timings (ms): { {k: round(v) for k, v in timings.items()} }")
    print("Emoji evidence available in", int(avail[:, 2].sum()), "test tweets;",
          frame["evidence_status"].value_counts().to_dict())
    """),
    md("## 6.2 Comparative performance (frozen systems)"),
    code("""
    sel = FROZEN["selection"]
    fw = sel["fixed_weight_baseline"]; cb = sel["confidence_baseline"]
    em = avail[:, 2]
    systems = {
        "VADER": probs[:, 0],
        "DistilBERT": probs[:, 1],
        "Equal Fusion": fuse_equal(probs, avail),
        "Fixed Fusion": fuse_with_weights(probs, avail, np.array([fw["w_vader"], fw["w_distilbert"], fw["w_emoji"]])),
        "Dynamic Fusion": fuse_confidence(probs, avail, np.array([cb["prior_vader"], 1.0, 1.0]), cb["reliability_exponent"]),
        "DAAF": fused.fused,
    }
    description = {"VADER": "Lexicon-based engine (train-fitted probability mapping)", "DistilBERT": "Fine-tuned transformer engine",
                   "Emoji": "Emoji engine (only tweets with usable emoji evidence)", "Equal Fusion": "Equal branch contribution",
                   "Fixed Fusion": "Validation-selected fixed weights", "Dynamic Fusion": "Confidence-based dynamic weights (no fuzzy)",
                   "DAAF": "Fuzzy reliability-based adaptive fusion (frozen)"}
    rows = [{"system": k, "evaluated_on": "full test set", **classification_metrics(y, v.argmax(1))} for k, v in systems.items()]
    rows.insert(2, {"system": "Emoji", "evaluated_on": f"emoji-evidence subset (n={int(em.sum())})",
                    **classification_metrics(y[em], probs[em, 2].argmax(1))})
    final_metrics = pd.DataFrame(rows)
    final_metrics.insert(1, "description", final_metrics["system"].map(description))
    final_metrics.to_csv(OUT / "final_test_metrics.csv", index=False)
    display(final_metrics[["system", "evaluated_on", "n", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
                           "negative_f1", "neutral_f1", "positive_f1"]].round(4))
    """),
    code("""
    # Paired bootstrap: is DAAF's macro-F1 difference to DistilBERT distinguishable from resampling noise?
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(SEED)
    pd_, pb_ = systems["DAAF"].argmax(1), systems["DistilBERT"].argmax(1)
    diffs = []
    for _ in range(1000):
        idx = rng.integers(0, len(y), len(y))
        diffs.append(f1_score(y[idx], pd_[idx], average="macro") - f1_score(y[idx], pb_[idx], average="macro"))
    diffs = np.array(diffs)
    bootstrap = {"observed_macro_f1_difference_daaf_minus_distilbert": float(f1_score(y, pd_, average="macro") - f1_score(y, pb_, average="macro")),
                 "ci95_low": float(np.percentile(diffs, 2.5)), "ci95_high": float(np.percentile(diffs, 97.5)),
                 "share_of_resamples_daaf_better": float((diffs > 0).mean()), "resamples": 1000}
    print(json.dumps(bootstrap, indent=2))
    """),
    code("""
    fig, axes = plt.subplots(1, 4, figsize=(19, 4))
    for ax, k in zip(axes, ["VADER", "DistilBERT", "Fixed Fusion", "DAAF"]):
        cm = confusion(y, systems[k].argmax(1)); cm.to_csv(OUT / f"confusion_matrix_{k.lower().replace(' ', '_')}.csv")
        plot_confusion_matrix(cm, f"{k} (test)", ax=ax)
    plt.tight_layout(); plt.savefig(FIG / "test_confusion_matrices.png"); plt.show()
    cm = confusion(y[em], probs[em, 2].argmax(1)); cm.to_csv(OUT / "confusion_matrix_emoji_subset.csv")

    fm = final_metrics.copy(); fm["label"] = fm["system"] + np.where(fm["system"] == "Emoji", "*", "")
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["#8e44ad" if s == "DAAF" else ("#f39c12" if s == "Emoji" else "#95a5a6") for s in fm["system"]]
    ax.barh(fm["label"], fm["macro_f1"], color=colors)
    for i, v in enumerate(fm["macro_f1"]): ax.text(v + 0.004, i, f"{v:.4f}", va="center", fontsize=8)
    ax.set_title("Test macro F1 by system (*emoji engine: emoji-evidence subset only)"); ax.set_xlabel("Macro F1"); ax.set_xlim(0, 1)
    ax.invert_yaxis(); plt.savefig(FIG / "test_macro_f1_comparison.png"); plt.show()
    """),
    md("## 6.3 Emoji contribution (test tweets with usable emoji evidence)"),
    code("""
    no_emoji = engine.fusion.fuse_frame(frame, active_branches=("vader", "distilbert"))
    m = em
    with_e, without_e = fused.predictions[m], no_emoji.predictions[m]
    changed = with_e != without_e
    emoji_contribution = {
        "emoji_subset_size": int(m.sum()),
        "mean_emoji_weight": float(fused.weights[m, 2].mean()),
        "mean_weights_on_subset": {b: float(fused.weights[m, j].mean()) for j, b in enumerate(BRANCHES)},
        "predictions_changed_by_emoji_branch": int(changed.sum()),
        "changed_and_now_correct": int((changed & (with_e == y[m])).sum()),
        "changed_and_now_wrong": int((changed & (without_e == y[m])).sum()),
        "metrics_on_subset": {
            "Emoji only": classification_metrics(y[m], probs[m, 2].argmax(1)),
            "DistilBERT only": classification_metrics(y[m], probs[m, 1].argmax(1)),
            "DAAF without emoji branch": classification_metrics(y[m], without_e),
            "DAAF with emoji branch": classification_metrics(y[m], with_e)},
    }
    sub = pd.DataFrame({k: {"accuracy": v["accuracy"], "macro_f1": v["macro_f1"]} for k, v in emoji_contribution["metrics_on_subset"].items()}).T
    display(sub.round(4))
    print({k: v for k, v in emoji_contribution.items() if k != "metrics_on_subset"})
    status_metrics = []
    for st, g in frame.groupby("evidence_status"):
        idx = g.index.to_numpy()
        status_metrics.append({"evidence_status": st, "n": len(idx), "daaf_macro_f1": classification_metrics(y[idx], fused.predictions[idx])["macro_f1"],
                               "distilbert_macro_f1": classification_metrics(y[idx], probs[idx, 1].argmax(1))["macro_f1"],
                               "mean_emoji_weight": float(fused.weights[idx, 2].mean())})
    status_metrics = pd.DataFrame(status_metrics); display(status_metrics.round(4))
    """),
    md("## 6.4 Reliability and weight analysis on test"),
    code("""
    pred_cols = ["vader_predicted_label", "bert_predicted_label", "emoji_predicted_label"]
    rel_rows = []
    from sklearn.metrics import roc_auc_score
    for j, b in enumerate(BRANCHES):
        mm = avail[:, j]
        correct = (frame.loc[mm, pred_cols[j]].to_numpy() == y[mm]).astype(int)
        rel_rows.append({"branch": b, "available": int(mm.sum()), "mean_reliability": fused.reliability[mm, j].mean(),
                         "mean_weight_when_available": fused.weights[mm, j].mean(), "weight_std": fused.weights[mm, j].std(),
                         "branch_accuracy": correct.mean(),
                         "auroc_reliability_vs_correct": roc_auc_score(correct, fused.reliability[mm, j]) if 0 < correct.mean() < 1 else np.nan})
    reliability_test = pd.DataFrame(rel_rows); display(reliability_test.round(4))
    reliability_test.to_csv(OUT / "reliability_and_weights_test.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for j, b in enumerate(BRANCHES):
        mm = avail[:, j]
        sns.histplot(fused.weights[mm, j], bins=40, ax=axes[0], label=f"{b} (n={mm.sum()})", alpha=.5, stat="density")
        sns.kdeplot(fused.reliability[mm, j], ax=axes[1], label=b, fill=True, alpha=.3, warn_singular=False)
    axes[0].set_title("Dynamic weight distribution (test, available branches)"); axes[0].set_xlabel("Weight"); axes[0].legend()
    axes[1].set_title("Fuzzy reliability distribution (test)"); axes[1].set_xlabel("Reliability"); axes[1].legend()
    plt.savefig(FIG / "test_weights_and_reliability.png"); plt.show()
    """),
    md("## 6.5 Calibration and confidence\n"
       "Raw VADER scores are not probabilities; the VADER row uses the train-fitted mapped probabilities. "
       "Confidence (max probability) does not guarantee correctness — ECE measures the gap between the two."),
    code("""
    cal_sets = {"VADER (mapped)": (y, probs[:, 0]), "DistilBERT": (y, probs[:, 1]), "Emoji (subset)": (y[em], probs[em, 2]),
                "Equal Fusion": (y, systems["Equal Fusion"]), "Fixed Fusion": (y, systems["Fixed Fusion"]),
                "Dynamic Fusion": (y, systems["Dynamic Fusion"]), "DAAF": (y, systems["DAAF"])}
    calibration = pd.DataFrame([{"system": k, "n": len(yy), **calibration_summary(yy, pp)} for k, (yy, pp) in cal_sets.items()])
    display(calibration.round(4)); calibration.to_csv(OUT / "calibration_metrics.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    for k in ["VADER (mapped)", "DistilBERT", "Emoji (subset)", "DAAF"]:
        bins = reliability_bins(*cal_sets[k], n_bins=10).dropna()
        axes[0].plot(bins["mean_confidence"], bins["accuracy"], "o-", label=k)
        sns.kdeplot(cal_sets[k][1].max(1), ax=axes[1], label=k, warn_singular=False)
    axes[0].set_title("Reliability diagram (test)"); axes[0].set_xlabel("Mean predicted confidence"); axes[0].set_ylabel("Observed accuracy"); axes[0].legend(fontsize=8)
    axes[1].set_title("Confidence distributions (test)"); axes[1].set_xlabel("Max class probability"); axes[1].legend(fontsize=8)
    plt.savefig(FIG / "calibration.png"); plt.show()
    """),
    md("## 6.6 Error analysis\nCategories are detected with transparent heuristics (regular expressions and branch outputs)."),
    code("""
    import re
    txt = frame["processed_text"]
    from daaf.emoji_branch import extract_emojis
    letters_without_emoji = [re.sub(r"[^A-Za-z]", "", re.sub(r"@user|http", "", t)) for t in txt]
    pv, pb, pe = probs[:, 0].argmax(1), probs[:, 1].argmax(1), frame["emoji_predicted_label"].to_numpy()
    disagree = (pv != pb) | (em & ((pe != pb) | (pe != pv)))
    daaf_pred = fused.predictions; daaf_conf = fused.fused.max(1)
    categories = {
        "sarcasm markers (#sarcasm, 'yeah right', 🙄, 'thanks a lot')": txt.str.contains(r"#sarcas|yeah right|thanks a lot|🙄|great\\.\\.\\.|/s\\b", case=False, regex=True),
        "negation (not, n't, never, no)": txt.str.contains(r"\\b(?:not|never|no|nothing|nobody|neither|nor)\\b|n't\\b", case=False, regex=True),
        "mixed sentiment (VADER pos>0 and neg>0)": (frame["vader_positive"] > 0) & (frame["vader_negative"] > 0),
        "ambiguous (DAAF top-2 margin < 0.1)": pd.Series(np.sort(fused.fused, 1)[:, -1] - np.sort(fused.fused, 1)[:, -2] < 0.1),
        "emoji-only text": pd.Series([len(l) == 0 and bool(extract_emojis(t)) for l, t in zip(letters_without_emoji, txt)]),
        "missing emojis (no emoji)": frame["evidence_status"] == "no_emoji",
        "unknown emojis only": frame["evidence_status"] == "unrecognized_only",
        "contains hashtag": txt.str.contains(r"#\\w+", regex=True),
        "branch disagreement": pd.Series(disagree),
        "incorrect high-confidence (DAAF conf ≥ 0.9)": pd.Series((daaf_conf >= 0.9) & (daaf_pred != y)),
    }
    err_rows, examples = [], []
    for name, mask in categories.items():
        mask = mask.to_numpy(bool)
        if not mask.any():
            err_rows.append({"category": name, "n": 0}); continue
        err_rows.append({"category": name, "n": int(mask.sum()), "share_of_test": mask.mean(),
                         "daaf_accuracy": (daaf_pred[mask] == y[mask]).mean(), "distilbert_accuracy": (pb[mask] == y[mask]).mean(),
                         "vader_accuracy": (pv[mask] == y[mask]).mean(),
                         "daaf_macro_f1": classification_metrics(y[mask], daaf_pred[mask])["macro_f1"]})
        wrong = np.where(mask & (daaf_pred != y))[0][:4]
        for i in wrong:
            examples.append({"category": name, "sample_id": frame.loc[i, "sample_id"], "text": txt[i], "gold": CLASS_NAMES[y[i]],
                             "daaf": CLASS_NAMES[daaf_pred[i]], "daaf_confidence": round(float(daaf_conf[i]), 3),
                             "vader": CLASS_NAMES[pv[i]], "distilbert": CLASS_NAMES[pb[i]],
                             "emoji": CLASS_NAMES[pe[i]] if em[i] else "unavailable",
                             "weights": " / ".join(f"{w:.2f}" for w in fused.weights[i])})
    error_analysis = pd.DataFrame(err_rows); error_examples = pd.DataFrame(examples)
    display(error_analysis.round(4)); display(error_examples.head(20))
    error_analysis.to_csv(OUT / "error_analysis.csv", index=False); error_examples.to_csv(OUT / "error_examples.csv", index=False)
    """),
    md("## 6.7 Integration check: single-input path used by the frontend"),
    code("""
    from daaf.inference import InputValidationError
    sample_idx = [int(i) for i in np.random.default_rng(SEED).choice(len(test), 25, replace=False)] + list(np.where(em)[0][:15])
    mismatches = 0
    for i in sample_idx:
        r = engine.analyse(test.loc[i, "original_text"])
        if not np.allclose(list(r.final_probabilities.values()), fused.fused[i], atol=1e-5):
            mismatches += 1
    print(f"Single-input analyse() reproduces batch results for {len(sample_idx) - mismatches}/{len(sample_idx)} test tweets")
    assert mismatches == 0
    for bad in ["", "   ", "x" * (engine.max_input_characters + 1)]:
        try:
            engine.analyse(bad); raise AssertionError("invalid input accepted")
        except InputValidationError as exc:
            print("Rejected as expected:", str(exc)[:70])
    """),
    md("## 6.8 Runtime performance"),
    code("""
    examples = ["I absolutely love this product! 😍", "This is the worst experience I have ever had.",
                "The package arrived yesterday.", "I expected better, but the result was disappointing.", "Not bad at all! 😊"]
    engine.analyse(examples[0])  # warm-up
    lat = []
    for _ in range(10):
        for e in examples:
            t = time.perf_counter(); engine.analyse(e); lat.append((time.perf_counter() - t) * 1000)
    runtime = {
        "device": engine.load_report.device, "cuda_available": torch.cuda.is_available(), "cpu_threads": torch.get_num_threads(),
        "model_loading_seconds": load_seconds, "component_loading_seconds": engine.load_report.components,
        "single_input_latency_ms": {"mean": float(np.mean(lat)), "median": float(np.median(lat)), "p95": float(np.percentile(lat, 95)), "n": len(lat)},
        "batch_test_inference_seconds": batch_seconds, "batch_ms_per_tweet": 1000 * batch_seconds / len(test),
        "branch_batch_timings_ms": timings,
        "process_memory_mb": {"before_loading": mem0, "after_loading": mem_loaded, "after_test_inference": proc.memory_info().rss / 2**20},
        "gpu_execution": "not measured: no CUDA device available in this environment" if not torch.cuda.is_available() else "see device",
        "environment": environment_info(),
    }
    print(json.dumps({k: v for k, v in runtime.items() if k != "environment"}, indent=2, default=str))
    save_json(runtime, OUT / "runtime_performance.json")
    """),
    md("## 6.9 Save predictions and the final report"),
    code("""
    test_out = frame[["sample_id", "gold_label", "processed_text", "vader_positive", "vader_negative", "vader_neutral", "vader_compound",
                      "vader_probability_negative", "vader_probability_neutral", "vader_probability_positive", "vader_predicted_label",
                      "bert_probability_negative", "bert_probability_neutral", "bert_probability_positive", "bert_predicted_label",
                      "bert_confidence", "bert_entropy", "bert_margin", "emojis", "evidence_status", "emoji_evidence_available",
                      "emoji_probability_negative", "emoji_probability_neutral", "emoji_probability_positive", "emoji_predicted_label"]] \\
        .merge(fused.to_frame(frame["sample_id"]), on="sample_id")
    test_out.to_csv(OUT / "test_predictions.csv", index=False)

    s4 = pd.read_csv(PATHS.stage_output(4) / "validation_metrics" / "engine_metrics.csv")
    s5 = pd.read_csv(PATHS.stage_output(5) / "dynamic_fusion_comparison.csv")
    hist = load_json(PATHS.models_distilbert / "training_history.json")
    report = {
        "dataset": load_json(PATHS.data_raw / "raw_manifest.json"),
        "stage_2_summary": pd.read_csv(PATHS.stage_output(2) / "cleaning_summary.csv").to_dict(orient="records"),
        "emoji_evidence_counts": frame["evidence_status"].value_counts().to_dict(),
        "training": {"distilbert_best_epoch": hist["best_epoch"], "distilbert_best_validation_macro_f1": hist["best_validation_macro_f1"],
                     "distilbert_history": hist["history"], "distilbert_training_hours": hist.get("total_seconds", 0) / 3600,
                     "emoji_model": load_json(PATHS.models_emoji / "emoji_model_info.json")["selected_model"]},
        "validation_engine_metrics": s4.to_dict(orient="records"),
        "validation_fusion_comparison": s5.to_dict(orient="records"),
        "test_metrics": final_metrics.to_dict(orient="records"),
        "bootstrap_daaf_vs_distilbert": bootstrap,
        "emoji_contribution": emoji_contribution,
        "emoji_status_metrics": status_metrics.to_dict(orient="records"),
        "reliability_test": reliability_test.to_dict(orient="records"),
        "calibration": calibration.to_dict(orient="records"),
        "error_analysis": error_analysis.to_dict(orient="records"),
        "runtime": {k: v for k, v in runtime.items() if k != "environment"},
        "frozen_configuration": FROZEN,
    }
    save_json(report, OUT / "final_performance_report.json")
    print("Saved:", sorted(p.name for p in OUT.iterdir()))
    """),
    code("""
    import subprocess
    res = subprocess.run([sys.executable, str(ROOT / "core" / "tools" / "write_performance_report.py")], capture_output=True, text=True)
    print(res.stdout[-500:], res.stderr[-2000:])
    assert res.returncode == 0
    """),
    md("""
    ## 6.10 Web application
    The Streamlit frontend (`app.py`) creates one cached `DAAFInference` instance (`st.cache_resource`) and calls
    `analyse()` — the method verified above. Start it with:

    ```bash
    streamlit run app.py
    ```

    **Stage 6 complete.**
    """),
]

if __name__ == "__main__":
    print(write_notebook("DAAF_Stage_6_Evaluation_Integration.ipynb", stage6))
