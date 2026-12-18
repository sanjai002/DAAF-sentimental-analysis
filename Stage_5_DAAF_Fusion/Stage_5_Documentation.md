# Stage 5 — DAAF Reliability Estimation and Adaptive Fusion

Stage 5 combines the three engines from Stage 4 into one decision. A single fixed mix would trust each engine
equally on texts where it is strong and where it is weak. **DAAF (Dynamic Adaptive Aggregation Fusion)** instead
estimates, for each input, how reliable every engine is, and weights the engines accordingly:

1. **Reliability:** for each engine, indicators such as confidence, uncertainty and evidence go into a fuzzy-logic
   system, which outputs a reliability score between 0 and 1.
2. **Weights:** the reliabilities become weights over the engines available for that input. The emoji engine gets
   weight 0 when the text has no recognised emoji.
3. **Fusion:** the engines' probabilities are averaged with these weights, and the highest fused probability is
   the result.

The settings are chosen on the **validation split** and then **frozen**. Stage 6 and the app use the frozen
configuration unchanged.

## In this folder

| File | What it is |
|---|---|
| `Stage_5_DAAF_Fusion.ipynb` | The notebook. Run it to produce everything in `results/`. |
| `Stage_5_Documentation.md` | This document. |
| `Stage_5_Presentation.pptx` | Slides summarising the stage and its results. |
| `results/` | Files written by the notebook, including the frozen configuration in `results/models/fuzzy_system/`. |

## How to run

Run Stages 1–4 first, then open `Stage_5_DAAF_Fusion.ipynb` and choose **Run All**. It takes about 5 minutes.

## Input

* Validation predictions of the three engines: `Stage_4_Sentiment_Engines/results/*_predictions/`.
* Fuzzy-system settings: `core/configs/fuzzy_config.json` and `core/configs/fusion_config.json`.

## What the notebook does

1. Computes reliability features for each engine and runs the fuzzy reliability systems.
2. Compares fusion strategies on validation: equal weights, fixed weights, confidence-based dynamic weights, and
   DAAF with fuzzy reliability.
3. Tunes DAAF on validation (fuzzy rule variant, reliability exponent γ, VADER prior) and runs ablations
   (engine subsets and rule groups).
4. Freezes the selected configuration and checks that the frozen files reproduce the validation results exactly.

## Results (`results/`)

| File or folder | Content |
|---|---|
| `models/fuzzy_system/fusion_config_frozen.json`, `fuzzy_config_frozen.json` | **The frozen DAAF configuration** used by Stage 6 and the app. |
| `validation_fusion_results.csv`, `dynamic_fusion_comparison.csv`, `fixed_weight_comparison.csv` | Comparison of fusion strategies on validation. |
| `daaf_tuning_grid.csv` | Every configuration tried during tuning. |
| `ablation_results.csv` | Results with engine subsets and rule-group variants. |
| `branch_reliability.csv`, `dynamic_weights.csv`, `reliability_validity.csv` | Per-tweet reliabilities and weights, and how well reliability tracks correctness. |
| `fused_probabilities.csv`, `validation_fusion_predictions.csv` | Fused validation predictions. |
| `fuzzy_rules.json`, `fuzzy_membership_config.json`, `example_fuzzy_trace.json` | The rule base, membership functions and a worked example. |
| `agreement_analysis.csv`, `illustrative_inputs_plain_daaf.csv` | Engine agreement analysis and illustrative inputs. |
| `fusion_visualizations/` | Membership functions, a worked fuzzy-inference example, comparison and weight charts. |

## Key results (validation)

| System | Validation accuracy | Validation macro F1 |
|---|---:|---:|
| VADER only | 59.65 % | 0.557 |
| DistilBERT only | 74.95 % | 0.733 |
| Equal-weight fusion | 74.15 % | 0.723 |
| Fixed-weight fusion | 75.30 % | 0.737 |
| Confidence-based dynamic fusion (tuned) | 74.80 % | 0.732 |
| **DAAF (tuned, frozen)** | **74.80 %** | **0.732** |

* **Selected configuration:** rule variant `with_agreement`, reliability exponent γ = 0.5, priors VADER 0.5,
  DistilBERT 1, emoji 1.
* These are validation figures used to choose settings, so they are optimistic for the tuned systems. The
  independent test results are in Stage 6.
* Fusion stays close to DistilBERT alone, because DistilBERT is much stronger than VADER and the emoji engine has
  no evidence on validation tweets.

---

# Method in detail

The implementation is in `core/src/daaf/fuzzy_reliability.py` and `core/src/daaf/fusion.py`. The Stage 5 and
Stage 6 notebooks and the web app all call these modules, so the method below is exactly what runs.

## 1. Branch probability inputs
* `P_v`, `P_b` and `P_e` are three-class vectors in the order [Negative, Neutral, Positive].
* `validate_probabilities` requires every **available** vector to be finite, non-negative and to sum to 1
  (tolerance 1e-4, with tiny drift renormalised). Unavailable vectors are set to 0 and never used.
* `P_v` is the train-fitted mapped VADER probability, not the raw scores.

## 2. Reliability features (`reliability_features`)
All features are scaled to [0, 1]. Confidence is rescaled from the max probability as
`(max_p − 1/3) / (2/3)`, so a uniform vector scores 0.

| Branch | Input | Definition |
|---|---|---|
| VADER | confidence | rescaled max mapped probability |
| | strength | \|compound\| |
| | polarity_gap | \|pos − neg\| |
| | consistency | 1 if the threshold label equals the mapped label |
| | agreement* | share of other available engines with the same label |
| DistilBERT | confidence | rescaled max softmax probability |
| | certainty | 1 − H(P)/log 3 |
| | margin | top-1 − top-2 probability |
| | agreement* | as above |
| Emoji | confidence | rescaled max classifier probability |
| | evidence | min(1, recognised emojis / 3) |
| | coverage | recognised / all emojis |
| | consistency | dominant-polarity share of the recognised emojis |
| | polarity | min(1, \|mean lexicon score\| / 0.5) |
| | agreement* | as above |

\* Agreement is used only by the `with_agreement` variant. Agreement does not imply correctness, so it is
evaluated as an optional rule group rather than assumed to help.

## 3. Mamdani fuzzy inference (`MamdaniFIS`)
1. **Fuzzification.** Each input has linguistic terms such as Low, Medium and High, defined by triangular or
   trapezoidal membership functions over [0, 1] (`core/configs/fuzzy_config.json`). Inputs are clipped to [0, 1],
   and NaN or inf raises `ValueError`.
2. **Rule evaluation.** The firing strength is the min (AND) or max (OR) of the antecedent degrees, times the
   rule weight.
3. **Implication.** The consequent output set is clipped at the firing strength (min).
4. **Aggregation.** The clipped sets are combined by point-wise max.
5. **Defuzzification.** The centroid of the aggregated set is taken on a 201-point grid over [0, 1]. If no rule
   fires, the result is 0.
6. **Interpretation.** The reliability `r ∈ [0, 1]` is an estimated trustworthiness, not a probability that the
   prediction is correct.

The output terms are Low (trap 0, 0, 0.15, 0.45), Medium (tri 0.25, 0.5, 0.75) and High (trap 0.55, 0.85, 1, 1).
The engine is vectorised over samples. A unit test cross-checks it against **scikit-fuzzy**'s reference
implementation on the DistilBERT rule base, with a maximum difference below 0.02.

### Rule base (summary)
Each rule belongs to a group:
* `confidence` — confidence High → High, Medium → Medium, Low → Low (all engines).
* `uncertainty`:
  * VADER: strong strength and consistent → High; moderate → Medium; weak strength with a small polarity gap
    → Low; large gap and consistent → High (weight 0.7); inconsistent → Low.
  * DistilBERT: high certainty and large margin → High; medium certainty or margin → Medium; low certainty
    → Low; small margin → Low.
  * Emoji: strong polarity with high consistency and coverage → High; high evidence and consistency → High
    (0.7); moderate polarity → Medium; medium evidence → Medium (0.5); weak polarity, low coverage or low
    consistency → Low.
* `agreement` — agreement High → High (0.6); Low → Low (0.6).

The variants enable groups as follows:
* `confidence_only` = {confidence}
* `confidence_uncertainty` = {confidence, uncertainty} (the default)
* `with_agreement` = all three groups

The complete, readable rule table with firing traces is in `results/fuzzy_rules.json` and in the Stage 5
notebook. Membership-function plots are in `results/fusion_visualizations/`.

## 4. Dynamic weight generation (`compute_dynamic_weights`)
```
raw_i = a_i · π_i · r_i^γ                       a_i ∈ {0,1} availability, π_i ≥ 0 prior, γ > 0
w_i   = raw_i / (Σ_j raw_j + ε)                 ε = 1e-9, then renormalised exactly over available engines
fallback: if Σ_j raw_j ≤ 1e-6 → w_i = a_i / Σ_j a_j   (equal weights over available engines)
```
* **Guaranteed invariants (tested):**
  * `w_i ≥ 0`.
  * `Σ_i w_i = 1`.
  * `w_i = 0` for unavailable engines.
  * Weights are renormalised when the emoji engine is missing, so the others are not shrunk.
  * Weights depend on the sample.
* With π = 1 and γ = 1 the formula reduces to the plain rule `w_i = r_i / (r_v + r_b + r_e + ε)`.
* **Selection (Stage 5, validation only):**
  * Search space: fuzzy variant × γ ∈ {0.5, 1, 2, 3} × VADER prior ∈ {0.25 … 8}, with the DistilBERT prior
    fixed at 1.
  * The **emoji prior is fixed at 1**, because the validation split has no emoji evidence and it cannot be tuned.
  * The best configuration by macro F1 is frozen to `results/models/fuzzy_system/fusion_config_frozen.json`. The
    fuzzy configuration used is stored next to it, in `fuzzy_config_frozen.json`.

## 5. Aggregation (`aggregate`)
```
P_DAAF = w_v·P_v + w_b·P_b + w_e·P_e        (einsum over branches)
final  = argmax(P_DAAF)
```
The fused vector is checked to be finite and normalised.

## 6. Baselines (same module)
| Baseline | Implementation |
|---|---|
| Single engines | the engine's own probabilities |
| Equal fusion | `fuse_equal`: equal weights over available engines |
| Fixed fusion | `fuse_with_weights`: emoji share fixed a priori at 1/3; VADER:DistilBERT split selected on validation |
| Confidence-based dynamic | `fuse_confidence`: reliability = rescaled max probability (no fuzzy inference), with the same γ/prior search |
| DAAF | `DAAFFusion`: fuzzy reliability, frozen configuration |

Ablations use `DAAFFusion.fuse_frame(frame, active_branches=...)` to fuse engine subsets, and the rule-group
variants to test the reliability features.

## 7. Failure handling
| Case | Behaviour |
|---|---|
| No recognised emoji | Emoji engine unavailable: `r_e = 0`, `w_e = 0`, no probabilities shown |
| All reliabilities ≈ 0 | Equal-weight fallback; `fallback_used = True` is reported |
| NaN, inf or unnormalised input | `FusionError`; no result is returned |
| Missing model or frozen configuration | `FileNotFoundError` naming the stage to run; the app shows a path-free message |

## Next stage

[Stage 6 — Evaluation and App](../Stage_6_Evaluation_and_App/Stage_6_Documentation.md) evaluates the frozen
system once on the test split and runs the web app.
