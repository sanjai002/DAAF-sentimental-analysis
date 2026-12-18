"""Generate the Stage 5 notebook."""

from nb_common import SETUP, code, md, write_notebook

stage5 = [
    md("""
    # DAAF Stage 5 — Fuzzy Reliability and Dynamic Adaptive Fusion

    | | |
    |---|---|
    | **Input** | Stage 4 validation predictions of the three engines (`Stage_4_Sentiment_Engines/results/*_predictions/validation_*.csv`) |
    | **Output** | `Stage_5_DAAF_Fusion/results/*` (fusion results, reliability, weights, comparisons, ablations, agreement analysis, visualisations); frozen configuration in `Stage_5_DAAF_Fusion/results/models/fuzzy_system/` |
    | **Shared code** | `daaf.fuzzy_reliability`, `daaf.fusion` (the frontend uses exactly these modules) |

    **DAAF in one line:** for each input, a Mamdani fuzzy system per branch turns confidence/evidence indicators
    into a reliability `r_i ∈ [0,1]`; weights are `w_i = a_i·π_i·r_i^γ / Σ_j a_j·π_j·r_j^γ` over *available*
    branches (`a_i` = availability); the output is `P_DAAF = Σ_i w_i·P_i` and the label is `argmax P_DAAF`.
    With `π = 1, γ = 1` this is exactly the plain normalised-reliability rule `w_i = r_i / Σ r_j`.

    All tuning uses the **validation split only**. The selected configuration is frozen at the end of this
    notebook before the test split is touched in Stage 6.
    """),
    code(SETUP),
    code("""
    from sklearn.metrics import roc_auc_score
    from daaf.config import BRANCHES
    from daaf.fuzzy_reliability import FuzzyReliabilitySystem, reliability_features, membership
    from daaf.fusion import (DAAFFusion, merge_branch_outputs, branch_tensors, validate_probabilities, compute_dynamic_weights,
                             aggregate, fuse_equal, fuse_with_weights, fuse_confidence, confidence_reliability, tune_daaf)
    from daaf.metrics import classification_metrics, metrics_table, confusion, plot_confusion_matrix
    OUT = PATHS.stage_output(5); VIS = OUT / "fusion_visualizations"; VIS.mkdir(exist_ok=True)
    S4 = PATHS.stage_output(4)
    FUZZY = load_config("fuzzy"); FUSION = load_config("fusion")
    def load_preds(split):
        return merge_branch_outputs(pd.read_csv(S4 / "vader_predictions" / f"{split}_vader_predictions.csv"),
                                    pd.read_csv(S4 / "distilbert_predictions" / f"{split}_distilbert_predictions.csv"),
                                    pd.read_csv(S4 / "emoji_predictions" / f"{split}_emoji_predictions.csv", keep_default_na=False,
                                                na_values={c: [""] for c in ["emoji_probability_negative", "emoji_probability_neutral",
                                                                              "emoji_probability_positive", "emoji_confidence"]}))
    val = load_preds("validation")
    y = val["gold_label"].to_numpy()
    probs, avail = branch_tensors(val)
    probs = validate_probabilities(probs, avail)
    print("validation samples:", len(val), "| branch availability:", dict(zip(BRANCHES, avail.sum(0))))
    """),
    md("""
    ### Consequence of the dataset finding
    The validation split has **no emoji evidence** (TweetEval train/validation contain no emojis), so on validation
    the emoji branch is always unavailable and correctly receives zero weight. Its fuzzy rules and its prior are
    therefore set **a priori** (prior `π_e = 1`, same as DistilBERT) and cannot be tuned; only VADER/DistilBERT
    parameters are selected here. The emoji branch's real contribution is measured on the test split in Stage 6,
    after freezing. Illustrative emoji inputs are run through the real engines in §5.4 to show the mechanism.
    """),
    md("## 5.1 Branch reliability features (all scaled to [0, 1])"),
    code("""
    feats = reliability_features(val)
    rows = []
    for b in BRANCHES:
        for k, v in feats[b].items():
            m = avail[:, BRANCHES.index(b)]
            rows.append({"branch": b, "input": k, "description": FUZZY["branches"][b]["inputs"][k]["description"],
                         "mean (available)": v[m].mean() if m.any() else np.nan, "std": v[m].std() if m.any() else np.nan})
    display(pd.DataFrame(rows).round(3))
    """),
    md("""
    ## 5.2 Fuzzy inference system
    * **Fuzzification:** triangular/trapezoidal membership functions (`core/configs/fuzzy_config.json`).
    * **Rule evaluation:** AND = min, OR = max, firing strength × rule weight.
    * **Implication:** min (clipping); **aggregation:** max; **defuzzification:** centroid over 201 points.
    * Rule groups: `confidence` (probability confidence), `uncertainty` (entropy, margin, evidence strength,
      consistency), `agreement` (cross-branch agreement). Variants combine groups for ablation.
    """),
    code("""
    system = FuzzyReliabilitySystem(FUZZY, FUZZY["default_variant"])
    full = FuzzyReliabilitySystem(FUZZY, "with_agreement")
    rule_table = full.rule_table()
    display(rule_table)
    x = np.linspace(0, 1, 201)
    for b in BRANCHES:
        inputs = FUZZY["branches"][b]["inputs"]
        fig, axes = plt.subplots(1, len(inputs) + 1, figsize=(3.3 * (len(inputs) + 1), 2.8))
        for ax, (name, spec) in zip(axes, list(inputs.items()) + [("reliability (output)", {"terms": FUZZY["output"]["terms"]})]):
            for term, mf in spec["terms"].items():
                ax.plot(x, membership(x, mf), label=term)
            ax.set_title(f"{b}: {name}", fontsize=9); ax.set_xlabel("value"); ax.set_ylabel("membership"); ax.legend(fontsize=7)
        plt.tight_layout(); plt.savefig(VIS / f"membership_functions_{b}.png"); plt.show()
    """),
    code("""
    # Example fuzzy inference trace (a real validation sample, DistilBERT branch)
    i = int(np.argmin(np.abs(feats["distilbert"]["confidence"] - 0.55)))
    trace = system.explain("distilbert", {k: v[i] for k, v in feats["distilbert"].items()})
    print("Sample:", val.loc[i, "sample_id"], "| inputs:", {k: round(v, 3) for k, v in trace["inputs"].items()})
    display(pd.DataFrame(trace["rules"]).round(3))
    print("Defuzzified reliability:", round(trace["reliability"], 4))
    fis = system.systems["distilbert"]
    _, det = fis.evaluate({k: np.atleast_1d(v[i]) for k, v in feats["distilbert"].items()}, return_details=True)
    plt.figure(figsize=(6, 2.8))
    for t, mf in fis._out_mf.items(): plt.plot(fis.universe, mf, "--", lw=1, label=f"output: {t}")
    plt.fill_between(fis.universe, det["aggregated"][0], alpha=.4, label="aggregated (clipped) set")
    plt.axvline(trace["reliability"], c="k", label=f"centroid = {trace['reliability']:.3f}")
    plt.title("Mamdani aggregation and centroid defuzzification"); plt.xlabel("reliability"); plt.ylabel("membership"); plt.legend(fontsize=7)
    plt.savefig(VIS / "example_fuzzy_inference.png"); plt.show()
    save_json({"sample_id": val.loc[i, "sample_id"], **trace}, OUT / "example_fuzzy_trace.json")
    """),
    md("## 5.3 Reliability estimates and their validity\n"
       "Reliability is an estimated trustworthiness, not a probability of correctness. A useful reliability should "
       "nevertheless rank correct predictions above incorrect ones; this is measured with the AUROC of reliability "
       "versus branch correctness (0.5 = no information)."),
    code("""
    pred_cols = {"vader": "vader_predicted_label", "distilbert": "bert_predicted_label", "emoji": "emoji_predicted_label"}
    rel_by_variant, auc_rows = {}, []
    for variant in FUZZY["variants"]:
        sysv = FuzzyReliabilitySystem(FUZZY, variant)
        r = sysv.estimate(feats, {b: avail[:, j] for j, b in enumerate(BRANCHES)})
        rel_by_variant[variant] = np.column_stack([r[b] for b in BRANCHES])
        for j, b in enumerate(BRANCHES):
            m = avail[:, j]
            if m.sum() == 0 or len(set((val.loc[m, pred_cols[b]] == y[m]))) < 2:
                auc_rows.append({"variant": variant, "branch": b, "n": int(m.sum()), "auroc_vs_correctness": np.nan}); continue
            correct = (val.loc[m, pred_cols[b]].to_numpy() == y[m]).astype(int)
            auc_rows.append({"variant": variant, "branch": b, "n": int(m.sum()), "mean_reliability": r[b][m].mean(),
                             "accuracy": correct.mean(), "auroc_vs_correctness": roc_auc_score(correct, r[b][m])})
    conf_rel = confidence_reliability(probs, avail)
    for j, b in enumerate(BRANCHES):
        m = avail[:, j]
        if m.sum():
            correct = (val.loc[m, pred_cols[b]].to_numpy() == y[m]).astype(int)
            auc_rows.append({"variant": "confidence (no fuzzy)", "branch": b, "n": int(m.sum()), "mean_reliability": conf_rel[m, j].mean(),
                             "accuracy": correct.mean(), "auroc_vs_correctness": roc_auc_score(correct, conf_rel[m, j])})
    reliability_validity = pd.DataFrame(auc_rows)
    display(reliability_validity.round(4))
    reliability_validity.to_csv(OUT / "reliability_validity.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    R = rel_by_variant[FUZZY["default_variant"]]
    for j, b in enumerate(BRANCHES[:2]):
        correct = val[pred_cols[b]].to_numpy() == y
        bins = pd.qcut(R[:, j], 10, duplicates="drop")
        acc = pd.Series(correct).groupby(bins, observed=True).mean()
        axes[0].plot([iv.mid for iv in acc.index], acc.values, "o-", label=b)
        sns.kdeplot(R[:, j], ax=axes[1], label=b, fill=True, alpha=.3)
    axes[0].set_title("Branch accuracy by reliability decile (validation)"); axes[0].set_xlabel("Fuzzy reliability"); axes[0].set_ylabel("Accuracy"); axes[0].legend()
    axes[1].set_title("Reliability distributions (validation)"); axes[1].set_xlabel("Fuzzy reliability"); axes[1].set_ylabel("Density"); axes[1].legend()
    plt.savefig(VIS / "reliability_vs_accuracy.png"); plt.show()
    """),
    md("## 5.4 Dynamic weights and DAAF aggregation (plain rule: π = 1, γ = 1)"),
    code("""
    plain = DAAFFusion({**FUSION, "branch_priors": {b: 1.0 for b in BRANCHES}, "reliability_exponent": 1.0}, FUZZY)
    fo = plain.fuse_frame(val)
    W = fo.weights
    assert np.all(W >= 0) and np.allclose(W.sum(1), 1) and np.all(W[~avail] == 0)
    assert np.allclose(fo.fused.sum(1), 1)
    print("Invariants hold: non-negative weights, sum to one, zero weight for unavailable branches, normalised output.")
    print("Weights vary per input -> std per branch:", dict(zip(BRANCHES, W.std(0).round(4))))
    print("Fallback used for", int(fo.fallback.sum()), "samples")
    display(pd.DataFrame(W, columns=BRANCHES).describe().round(3))
    """),
    code("""
    # Illustrative inputs through the REAL Stage 4 engines (no labels; demonstrates emoji availability handling)
    from daaf.vader_branch import VaderEngine, VaderProbabilityMapper, vader_outputs
    from daaf.bert_branch import DistilBertPredictor
    from daaf.emoji_branch import EmojiSentimentModel
    from daaf.preprocessing import prepare_text
    demo_texts = ["I absolutely love this product! 😍", "This is the worst experience I have ever had.",
                  "The package arrived yesterday.", "I expected better, but the result was disappointing.",
                  "Not bad at all! 😊", "Great, another delay... 🙄😡", "Exam tomorrow 😭😭"]
    proc = [prepare_text(t) for t in demo_texts]
    demo = pd.concat([pd.DataFrame({"sample_id": [f"demo_{i}" for i in range(len(proc))]}),
                      vader_outputs(VaderEngine(), VaderProbabilityMapper.load(), proc),
                      DistilBertPredictor().predict(proc).drop(columns="sample_id"),
                      EmojiSentimentModel.load().predict(proc)], axis=1)
    dfo = plain.fuse_frame(demo)
    demo_table = pd.DataFrame({"text": demo_texts, "VADER": [CLASS_NAMES[i] for i in demo["vader_predicted_label"]],
                               "DistilBERT": [CLASS_NAMES[i] for i in demo["bert_predicted_label"]],
                               "Emoji": [CLASS_NAMES[i] if a else "unavailable" for i, a in zip(demo["emoji_predicted_label"], demo["emoji_evidence_available"])]})
    for j, b in enumerate(BRANCHES):
        demo_table[f"r_{b}"] = dfo.reliability[:, j].round(3); demo_table[f"w_{b}"] = dfo.weights[:, j].round(3)
    demo_table["DAAF"] = [CLASS_NAMES[i] for i in dfo.predictions]
    display(demo_table)
    demo_table.to_csv(OUT / "illustrative_inputs_plain_daaf.csv", index=False)
    """),
    md("## 5.5 Baselines and DAAF tuning on validation"),
    code("""
    from sklearn.metrics import f1_score
    results = {}
    results["VADER only"] = probs[:, 0]
    results["DistilBERT only"] = probs[:, 1]
    results["Equal-weight fusion"] = fuse_equal(probs, avail)

    # Fixed weights: emoji share fixed a priori at 1/3 (not tunable on validation); VADER:DistilBERT split tuned.
    fixed_rows = []
    for a in np.round(np.arange(0, 1.0001, FUSION["tuning"]["fixed_weight_grid_step"]), 3):
        wv, wb, we = a * 2 / 3, (1 - a) * 2 / 3, 1 / 3
        p = fuse_with_weights(probs, avail, np.array([wv, wb, we]))
        fixed_rows.append({"w_vader": wv, "w_distilbert": wb, "w_emoji": we, "vader_share": a,
                           "macro_f1": f1_score(y, p.argmax(1), average="macro"), "accuracy": (p.argmax(1) == y).mean()})
    fixed_table = pd.DataFrame(fixed_rows).sort_values(["macro_f1", "accuracy"], ascending=False)
    best_fixed = fixed_table.iloc[0]
    results["Fixed-weight fusion"] = fuse_with_weights(probs, avail, best_fixed[["w_vader", "w_distilbert", "w_emoji"]].to_numpy(float))
    fixed_table.to_csv(OUT / "fixed_weight_comparison.csv", index=False)
    print("Selected fixed weights:", best_fixed[["w_vader", "w_distilbert", "w_emoji"]].round(3).to_dict())

    # Confidence-based dynamic fusion (no fuzzy inference): plain and tuned (same grid as DAAF)
    results["Dynamic fusion (confidence, plain)"] = fuse_confidence(probs, avail)
    conf_rows = []
    for g in FUSION["tuning"]["reliability_exponents"]:
        for pv in FUSION["tuning"]["prior_grid"]:
            p = fuse_confidence(probs, avail, np.array([pv, 1.0, 1.0]), g)
            conf_rows.append({"reliability_exponent": g, "prior_vader": pv, "macro_f1": f1_score(y, p.argmax(1), average="macro")})
    conf_table = pd.DataFrame(conf_rows).sort_values("macro_f1", ascending=False)
    bc = conf_table.iloc[0]
    results["Dynamic fusion (confidence, tuned)"] = fuse_confidence(probs, avail, np.array([bc["prior_vader"], 1, 1]), bc["reliability_exponent"])

    results["DAAF (fuzzy, plain π=1 γ=1)"] = fo.fused
    tuning = tune_daaf(val, y, FUSION, FUZZY, tunable_priors=("vader",))
    tuning.to_csv(OUT / "daaf_tuning_grid.csv", index=False)
    display(tuning.head(10).round(4))
    best = tuning.iloc[0]
    print("Selected DAAF configuration:", best[["fuzzy_variant", "reliability_exponent", "prior_vader", "prior_distilbert", "prior_emoji"]].to_dict())
    """),
    code("""
    final_cfg = {**FUSION, "fuzzy_variant": best["fuzzy_variant"], "reliability_exponent": float(best["reliability_exponent"]),
                 "branch_priors": {b: float(best[f"prior_{b}"]) for b in BRANCHES}}
    daaf = DAAFFusion(final_cfg, FUZZY)
    final = daaf.fuse_frame(val)
    results["DAAF (fuzzy, tuned) — final"] = final.fused
    comparison = metrics_table({k: (y, v.argmax(1)) for k, v in results.items()})
    comparison.insert(1, "uses_fuzzy_reliability", comparison["system"].str.startswith("DAAF"))
    comparison.insert(2, "sample_dependent_weights", comparison["system"].str.contains("Dynamic|DAAF"))
    emoji_row = {"system": "Emoji only", "n": 0, "note": "not evaluable on validation: 0 samples with emoji evidence"}
    comparison = pd.concat([comparison, pd.DataFrame([emoji_row])], ignore_index=True)
    display(comparison[["system", "uses_fuzzy_reliability", "sample_dependent_weights", "n", "accuracy", "macro_f1", "weighted_f1",
                        "negative_f1", "neutral_f1", "positive_f1"]].round(4))
    comparison.to_csv(OUT / "dynamic_fusion_comparison.csv", index=False)
    print("Note: these validation scores are optimistic for every tuned system (the same split was used for selection);"
          " the unbiased comparison is the Stage 6 test evaluation.")
    """),
    code("""
    c = comparison.dropna(subset=["macro_f1"]).sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colors = ["#8e44ad" if s.startswith("DAAF") else "#95a5a6" for s in c["system"]]
    ax.barh(c["system"], c["macro_f1"], color=colors)
    for i, v in enumerate(c["macro_f1"]): ax.text(v + 0.003, i, f"{v:.4f}", va="center", fontsize=8)
    ax.set_xlim(c["macro_f1"].min() - 0.05, c["macro_f1"].max() + 0.03)
    ax.set_title("Fusion strategies on validation (macro F1)"); ax.set_xlabel("Macro F1"); ax.set_ylabel("")
    plt.savefig(VIS / "fusion_comparison_validation.png"); plt.show()

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for j, b in enumerate(BRANCHES[:2]):
        sns.histplot(final.weights[:, j], bins=40, ax=axes[0], label=b, alpha=.5)
    axes[0].set_title("Distribution of dynamic weights (final DAAF, validation)"); axes[0].set_xlabel("Weight"); axes[0].set_ylabel("Samples"); axes[0].legend()
    plot_confusion_matrix(confusion(y, final.predictions), "Final DAAF (validation)", ax=axes[1])
    plt.tight_layout(); plt.savefig(VIS / "final_daaf_weights_and_confusion.png"); plt.show()
    """),
    md("## 5.6 Ablation and component analysis\nAll rows use the validation split."),
    code("""
    ab = []
    def add(group, name, fused, note=""):
        m = classification_metrics(y, fused.argmax(1)); ab.append({"group": group, "configuration": name, "note": note, **m})
    for subset in [("vader", "distilbert"), ("vader", "emoji"), ("distilbert", "emoji"), ("vader", "distilbert", "emoji")]:
        if not any(b in subset for b in ("vader", "distilbert")):
            continue
        fsub = daaf.fuse_frame(val, active_branches=subset)
        note = "emoji unavailable on validation -> identical to the single text branch" if "emoji" in subset and len(subset) == 2 else ""
        add("branch combination (final DAAF settings)", " + ".join(subset), fsub.fused, note)
    add("fuzzy vs no fuzzy", "no fuzzy: confidence weights (tuned)", results["Dynamic fusion (confidence, tuned)"])
    add("fuzzy vs no fuzzy", "fuzzy reliability (final DAAF)", final.fused)
    for variant in FUZZY["variants"]:
        sub = tuning[tuning["fuzzy_variant"] == variant].iloc[0]
        cfg_v = {**final_cfg, "fuzzy_variant": variant, "reliability_exponent": float(sub["reliability_exponent"]),
                 "branch_priors": {b: float(sub[f"prior_{b}"]) for b in BRANCHES}}
        label = {"confidence_only": "reliability: confidence only", "confidence_uncertainty": "reliability: confidence + uncertainty",
                 "with_agreement": "reliability: + cross-branch agreement"}[variant]
        add("reliability features (each variant at its best γ/prior)", label, DAAFFusion(cfg_v, FUZZY).fuse_frame(val).fused)
        cfg_p = {**final_cfg, "fuzzy_variant": variant, "reliability_exponent": 1.0, "branch_priors": {b: 1.0 for b in BRANCHES}}
        add("reliability features (plain π=1 γ=1)", label, DAAFFusion(cfg_p, FUZZY).fuse_frame(val).fused)
    ablation = pd.DataFrame(ab)
    display(ablation[["group", "configuration", "note", "accuracy", "macro_f1", "weighted_f1"]].round(4))
    ablation.to_csv(OUT / "ablation_results.csv", index=False)
    """),
    md("## 5.7 Branch agreement analysis (validation)"),
    code("""
    P = np.column_stack([val["vader_predicted_label"], val["bert_predicted_label"], val["emoji_predicted_label"]])
    groups = []
    for i in range(len(val)):
        preds = [P[i, j] for j in range(3) if avail[i, j]]
        k = len(set(preds))
        n_av = len(preds)
        if n_av == 3:
            g = "all three agree" if k == 1 else ("two agree" if k == 2 else "all disagree")
        else:
            g = ("emoji unavailable: VADER and DistilBERT agree" if k == 1 else "emoji unavailable: VADER and DistilBERT disagree")
        groups.append(g)
    val["agreement_group"] = groups
    rows = []
    for g in ["all three agree", "two agree", "all disagree", "emoji unavailable: VADER and DistilBERT agree",
              "emoji unavailable: VADER and DistilBERT disagree"]:
        m = val["agreement_group"].to_numpy() == g
        row = {"group": g, "samples": int(m.sum()), "emoji_unavailable": int((~avail[m, 2]).sum()) if m.any() else 0}
        if m.any():
            row.update({f"mean_weight_{b}": final.weights[m, j].mean() for j, b in enumerate(BRANCHES)})
            row.update({f"pred_dist_{c}": float((final.predictions[m] == i).mean()) for i, c in enumerate(CLASS_NAMES)})
            row.update({"daaf_accuracy": float((final.predictions[m] == y[m]).mean()),
                        "vader_accuracy": float((P[m, 0] == y[m]).mean()), "distilbert_accuracy": float((P[m, 1] == y[m]).mean()),
                        "daaf_macro_f1": classification_metrics(y[m], final.predictions[m])["macro_f1"]})
        rows.append(row)
    agreement = pd.DataFrame(rows)
    display(agreement.round(3))
    agreement.to_csv(OUT / "agreement_analysis.csv", index=False)
    """),
    md("## 5.8 Save outputs and freeze the configuration"),
    code("""
    fus = final.to_frame(val["sample_id"])
    keep = ["sample_id", "gold_label", "vader_probability_negative", "vader_probability_neutral", "vader_probability_positive",
            "vader_predicted_label", "bert_probability_negative", "bert_probability_neutral", "bert_probability_positive",
            "bert_predicted_label", "emoji_probability_negative", "emoji_probability_neutral", "emoji_probability_positive",
            "emoji_predicted_label", "emoji_evidence_available", "agreement_group"]
    results_frame = val[keep].merge(fus, on="sample_id")
    results_frame.to_csv(OUT / "validation_fusion_results.csv", index=False)
    results_frame[["sample_id", "gold_label", "daaf_predicted_label", "daaf_predicted_sentiment", "daaf_confidence"]] \\
        .to_csv(OUT / "validation_fusion_predictions.csv", index=False)
    fus[["sample_id"] + [f"{b}_{k}" for b in BRANCHES for k in ("available", "reliability")]].to_csv(OUT / "branch_reliability.csv", index=False)
    fus[["sample_id"] + [f"{b}_weight" for b in BRANCHES] + ["fallback_used"]].to_csv(OUT / "dynamic_weights.csv", index=False)
    fus[["sample_id"] + [f"daaf_probability_{c.lower()}" for c in CLASS_NAMES]].to_csv(OUT / "fused_probabilities.csv", index=False)

    save_json({"output": FUZZY["output"], "universe_resolution": FUZZY["universe_resolution"],
               "operators": {k: FUZZY[k] for k in ["and_operator", "or_operator", "implication", "aggregation", "defuzzification"]},
               "inputs": {b: FUZZY["branches"][b]["inputs"] for b in BRANCHES}}, OUT / "fuzzy_membership_config.json")
    save_json({"variants": FUZZY["variants"], "selected_variant": final_cfg["fuzzy_variant"],
               "rules": {b: FUZZY["branches"][b]["rules"] for b in BRANCHES},
               "readable": rule_table.to_dict(orient="records")}, OUT / "fuzzy_rules.json")
    selection = {"selected_on": "validation macro F1", "validation_macro_f1": float(best["macro_f1"]),
                 "validation_accuracy": float(best["accuracy"]),
                 "fixed_weight_baseline": best_fixed[["w_vader", "w_distilbert", "w_emoji"]].astype(float).to_dict(),
                 "confidence_baseline": {"reliability_exponent": float(bc["reliability_exponent"]), "prior_vader": float(bc["prior_vader"])},
                 "emoji_prior_note": "emoji prior fixed a priori at 1.0: validation contains no emoji evidence",
                 "frozen_before_test_evaluation": True}
    daaf.freeze(PATHS.models_fuzzy, {"selection": selection})
    save_json({**final_cfg, "frozen": True, "selection": selection}, OUT / "fusion_config.json")
    frozen = DAAFFusion.load_frozen()
    assert np.allclose(frozen.fuse_frame(val).fused, final.fused), "frozen configuration does not reproduce results"
    print("Frozen configuration written to Stage_5_DAAF_Fusion/results/models/fuzzy_system/ and verified to reproduce the validation results.")
    print(sorted(p.name for p in OUT.iterdir()))
    """),
    md("**Stage 5 complete.** The DAAF configuration is frozen; Stage 6 evaluates it once on the test split."),
]

if __name__ == "__main__":
    print(write_notebook("DAAF_Stage_5_DAAF_Fusion.ipynb", stage5))
