"""Render Stage_6_Evaluation_and_App/results/PERFORMANCE_REPORT.md from Stage_6_Evaluation_and_App/results/final_performance_report.json.

Every number in the report is read from the Stage 6 outputs; nothing is typed in by hand.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from daaf.config import get_paths
from daaf.utils import load_json


def table(rows: list[dict], cols: list[str], headers: list[str] | None = None, fmt: str = "{:.4f}") -> str:
    headers = headers or cols
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---:" if i else "---" for i in range(len(cols))) + "|"]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                cells.append("–" if v != v else fmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> None:
    paths = get_paths()
    r = load_json(paths.stage_output(6) / "final_performance_report.json")
    ds = r["dataset"]
    test = r["test_metrics"]
    daaf = next(x for x in test if x["system"] == "DAAF")
    bert = next(x for x in test if x["system"] == "DistilBERT")
    best = max((x for x in test if x["system"] != "Emoji"), key=lambda x: x["macro_f1"])
    boot = r["bootstrap_daaf_vs_distilbert"]
    ec = r["emoji_contribution"]
    rt = r["runtime"]
    tr = r["training"]
    fz = r["frozen_configuration"]
    diff = daaf["macro_f1"] - bert["macro_f1"]
    significant = boot["ci95_low"] > 0 or boot["ci95_high"] < 0
    verdict = (f"DAAF {'improves on' if diff > 0 else 'does not improve on'} the strongest single engine (DistilBERT) by "
               f"{diff:+.4f} macro F1 on the test set; the paired-bootstrap 95% interval for the difference is "
               f"[{boot['ci95_low']:+.4f}, {boot['ci95_high']:+.4f}], so the difference is "
               f"{'statistically distinguishable from' if significant else 'within'} resampling noise.")

    val_fusion = [x for x in r["validation_fusion_comparison"] if x.get("macro_f1") == x.get("macro_f1")]
    lines = [
        "# Sentiment Analysis Using DAAF — Technical Performance Report",
        "",
        f"*Generated automatically from `Stage_6_Evaluation_and_App/results/final_performance_report.json` on {date.today().isoformat()}.*",
        "All values below are actual results of the executed pipeline. Test-set results were computed once, after the",
        "models and the DAAF configuration were frozen in Stages 4 and 5.",
        "",
        "## 1. Summary",
        "",
        f"* **Primary metric (macro F1, test):** DAAF **{daaf['macro_f1']:.4f}**, DistilBERT {bert['macro_f1']:.4f}; "
        f"best system: **{best['system']}** ({best['macro_f1']:.4f}).",
        f"* {verdict}",
        f"* Emoji evidence was usable in **{ec['emoji_subset_size']}** of {daaf['n']} test tweets "
        f"(mean emoji weight there: {ec['mean_emoji_weight']:.3f}). The emoji branch changed "
        f"{ec['predictions_changed_by_emoji_branch']} DAAF predictions: {ec['changed_and_now_correct']} became correct, "
        f"{ec['changed_and_now_wrong']} became wrong.",
        "",
        "## 2. Dataset",
        "",
        f"* Source: `{ds['repository']}` (configuration `{ds['configuration']}`), Hub revision `{ds['revision'].get('sha')}`.",
        f"* Samples: " + ", ".join(f"{k} {v:,}" for k, v in ds["counts"].items()) + " (identical to the reference counts).",
        "* No record was removed in Stages 1–2. Duplicates are flagged, not deleted; there is no exact-text overlap between splits.",
        "* **Finding:** the train and validation splits contain no emoji characters (they are pure ASCII); only the test split",
        "  contains emojis. The emoji engine was therefore trained on the Emoji Sentiment Ranking annotations and its fusion",
        "  prior could not be tuned (see `Stage_4_Sentiment_Engines/Stage_4_Documentation.md`).",
        f"* Test emoji evidence status: " + ", ".join(f"{k}: {v}" for k, v in r["emoji_evidence_counts"].items()) + ".",
        "",
        "## 3. Model training summary",
        "",
        f"* DistilBERT best epoch: {tr['distilbert_best_epoch']} (validation macro F1 {tr['distilbert_best_validation_macro_f1']:.4f}); "
        f"training time {tr['distilbert_training_hours']:.2f} h on {rt['device'].upper()}.",
        f"* Emoji classifier: {tr['emoji_model']}.",
        "",
        table(tr["distilbert_history"], ["epoch", "train_loss", "validation_loss", "validation_accuracy", "validation_macro_f1"],
              ["Epoch", "Train loss", "Val loss", "Val accuracy", "Val macro F1"]),
        "",
        "## 4. Individual engines (validation)",
        "",
        table([x for x in r["validation_engine_metrics"] if x["split"] == "validation"],
              ["engine", "n", "accuracy", "macro_f1", "weighted_f1", "note"],
              ["Engine", "n", "Accuracy", "Macro F1", "Weighted F1", "Note"]),
        "",
        "## 5. Fusion strategies (validation, used for selection — optimistic for tuned systems)",
        "",
        table(val_fusion, ["system", "accuracy", "macro_f1", "weighted_f1"], ["System", "Accuracy", "Macro F1", "Weighted F1"]),
        "",
        "## 6. Final test performance",
        "",
        table(test, ["system", "evaluated_on", "n", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"],
              ["System", "Evaluated on", "n", "Accuracy", "Macro P", "Macro R", "Macro F1", "Weighted F1"]),
        "",
        "Per-class F1 (test):",
        "",
        table(test, ["system", "negative_f1", "neutral_f1", "positive_f1"], ["System", "Negative F1", "Neutral F1", "Positive F1"]),
        "",
        "## 7. Emoji contribution (test tweets with usable emoji evidence)",
        "",
        table([{"system": k, **v} for k, v in ec["metrics_on_subset"].items()], ["system", "n", "accuracy", "macro_f1"],
              ["System", "n", "Accuracy", "Macro F1"]),
        "",
        table(r["emoji_status_metrics"], ["evidence_status", "n", "daaf_macro_f1", "distilbert_macro_f1", "mean_emoji_weight"],
              ["Evidence status", "n", "DAAF macro F1", "DistilBERT macro F1", "Mean emoji weight"]),
        "",
        "## 8. Reliability and weight distribution (test)",
        "",
        "Reliability is an estimate of trustworthiness, not a probability of correctness. AUROC measures how well it",
        "ranks the branch's correct predictions above its incorrect ones (0.5 = uninformative).",
        "",
        table(r["reliability_test"], ["branch", "available", "mean_reliability", "mean_weight_when_available", "weight_std",
                                       "branch_accuracy", "auroc_reliability_vs_correct"],
              ["Branch", "Available", "Mean reliability", "Mean weight", "Weight std", "Branch accuracy", "AUROC"]),
        "",
        f"Frozen DAAF settings: fuzzy variant `{fz['fuzzy_variant']}`, reliability exponent γ = {fz['reliability_exponent']}, "
        f"branch priors {fz['branch_priors']}.",
        "",
        "## 9. Calibration (test)",
        "",
        table(r["calibration"], ["system", "n", "brier_score", "ece", "log_loss", "mean_confidence"],
              ["System", "n", "Brier", "ECE", "Log loss", "Mean confidence"]),
        "",
        "## 10. Error analysis (test)",
        "",
        table(r["error_analysis"], ["category", "n", "daaf_accuracy", "distilbert_accuracy", "vader_accuracy"],
              ["Category", "n", "DAAF acc.", "DistilBERT acc.", "VADER acc."]),
        "",
        "Examples of each category are in `Stage_6_Evaluation_and_App/results/error_examples.csv`.",
        "",
        "## 11. Runtime and memory",
        "",
        f"* Device: {rt['device']} (CUDA available: {rt['cuda_available']}); CPU threads: {rt['cpu_threads']}.",
        f"* Model loading: {rt['model_loading_seconds']:.1f} s.",
        f"* Single-input latency (end-to-end, {rt['single_input_latency_ms']['n']} runs): mean "
        f"{rt['single_input_latency_ms']['mean']:.1f} ms, median {rt['single_input_latency_ms']['median']:.1f} ms, "
        f"p95 {rt['single_input_latency_ms']['p95']:.1f} ms.",
        f"* Batch inference on the test split: {rt['batch_test_inference_seconds']:.1f} s ({rt['batch_ms_per_tweet']:.2f} ms per tweet).",
        f"* Process memory (RSS): {rt['process_memory_mb']['after_loading']:.0f} MB after loading, "
        f"{rt['process_memory_mb']['after_test_inference']:.0f} MB after test inference.",
        f"* GPU: {rt['gpu_execution']}.",
        "",
        "## 12. Limitations",
        "",
        "* TweetEval train/validation contain no emojis, so the emoji engine is trained on lexicon annotations rather than",
        "  TweetEval tweets, its fusion prior is not data-tuned, and its tweet-level quality is measured only on the",
        f"  {ec['emoji_subset_size']} test tweets with emoji evidence.",
        "* Fusion parameters were selected on the same validation split used for DistilBERT early stopping (2,000 tweets).",
        "* VADER and the emoji lexicon have fixed vocabularies; sarcasm, irony and domain shift remain hard for all engines.",
        "* Confidence and reliability scores do not guarantee correctness (see the calibration and high-confidence error rows).",
        "* The models were trained on English tweets from 2013–2017; other domains or languages may perform worse.",
        "",
    ]
    path = paths.stage_output(6) / "PERFORMANCE_REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print("Wrote", path.relative_to(paths.root))


if __name__ == "__main__":
    main()
