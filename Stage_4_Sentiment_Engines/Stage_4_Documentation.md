# Stage 4 — Independent Sentiment Engines

Stage 4 trains and evaluates the three sentiment engines separately, before they are combined in Stage 5:

| Engine | Technique | What it is good at |
|---|---|---|
| **A. VADER** | Lexicon and rules | Transparent; reacts to capitals, `!!!`, intensifiers and emoticons |
| **B. DistilBERT** | Fine-tuned transformer (`distilbert-base-uncased`) | Context, negation and word order; the strongest single engine |
| **C. Emoji** | Lexicon evidence + classifier | Emojis in short posts; only available when a recognised emoji is present |

Every engine outputs three probabilities in the same order: **[Negative, Neutral, Positive]**. Training uses the
train split; model choices use the validation split. **The test split is not used in this stage.**

## In this folder

| File | What it is |
|---|---|
| `Stage_4_Sentiment_Engines.ipynb` | The notebook. Run it to produce everything in `results/`. |
| `Stage_4_Documentation.md` | This document. |
| `Stage_4_Presentation.pptx` | Slides summarising the stage and its results. |
| `results/` | Files written by the notebook, including the trained models in `results/models/`. |

## How to run

Run Stages 1–3 first, then open `Stage_4_Sentiment_Engines.ipynb` and choose **Run All**.

* **The trained DistilBERT model is included** (`results/models/distilbert/best_model/`). The notebook reuses
  it instead of retraining, because `reuse_existing_checkpoint` is `true` in `core/configs/model_config.json`.
  The run then takes about 1 hour on a laptop CPU, mostly to compute DistilBERT predictions for all 47,615
  training and validation tweets.
* **To retrain DistilBERT from scratch** (about 5 hours on a 4-core laptop CPU, minutes on a GPU), set
  `reuse_existing_checkpoint` to `false`, or run `python core/tools/train_distilbert.py` from the project folder.
  Training saves its progress every 200 steps; if it is interrupted, run the same command again to continue.
* VADER and the emoji engine train in seconds.

## Input

* `Stage_2_Data_Cleaning_EDA/results/*_clean.csv` (text and labels).
* `Stage_3_Model_Input_Preparation/results/model_inputs/` (DistilBERT tensors and emoji features), plus the
  emoji feature extractor in `results/models/emoji/`.

## Results (`results/`)

| File or folder | Content |
|---|---|
| `models/vader/` | VADER probability mapper (`vader_probability_mapper.joblib`) and its coefficients. |
| `models/distilbert/` | Fine-tuned DistilBERT (`best_model/`), `training_history.json` and `training_log.txt`. |
| `models/emoji/` | Emoji classifier, feature extractor and model information. |
| `models/distilbert_v2/` | A tuning run that was tested but not selected (see part B, section 4). |
| `vader_predictions/`, `distilbert_predictions/`, `emoji_predictions/` | Train and validation predictions per engine, aligned by tweet ID. |
| `validation_metrics/` | Accuracy and F1 for each engine on validation, with a comparison chart. |
| `confusion_matrices/` | Validation confusion matrices. |
| `training_history/` | DistilBERT learning curves (loss, accuracy, F1 per epoch). |
| `vader_probability_mapper/`, `distilbert_model/`, `emoji_model/` | Model information and selection details. |

## Validation results

| Engine | Validation accuracy | Validation macro F1 |
|---|---:|---:|
| VADER (standard thresholds) | 56.75 % | 0.556 |
| VADER (trained probability mapping) | 59.65 % | 0.557 |
| **DistilBERT** | **74.95 %** | **0.733** |
| Emoji | – | – (the validation split has no emojis) |

Test-set results for every engine are reported once, in Stage 6.

---

# Part A — Engine documentation

## Engine A — VADER
* **Implementation:** NLTK `SentimentIntensityAnalyzer` (`daaf.vader_branch.VaderEngine`).
* **Input:** Stage 2 `clean_text`. VADER relies on capitalisation, punctuation, degree modifiers and
  emoticons, so the text is not lowercased.
* **Raw output:** `vader_positive`, `vader_negative`, `vader_neutral` (proportions) and `vader_compound` (normalised sum in [−1, 1]).
* **Baseline label:** compound ≥ 0.05 → Positive, compound ≤ −0.05 → Negative, otherwise Neutral. These are the
  standard thresholds, documented as defaults rather than tuned optima.
* **Probability mapping:** raw VADER scores are not probabilities.
  * `VaderProbabilityMapper` is a `StandardScaler` followed by a multinomial `LogisticRegression` on
    `[pos, neg, neu, compound, |compound|, compound²]`.
  * It is fitted on the **training split only** and evaluated on validation.
  * Coefficients are stored in `results/models/vader/vader_probability_mapper_info.json`.
* **Output columns:** raw scores, `vader_threshold_label`, `vader_probability_{negative,neutral,positive}`,
  `vader_predicted_label` (argmax of the mapped probabilities) and `vader_confidence`.

## Engine B — DistilBERT
* **Model:** `distilbert-base-uncased` with a sequence-classification head (3 labels), about 67M parameters.
* **Tokenisation:** max length 128, truncation and padding enabled. The Stage 3 tensors are padded to 128;
  batches are trimmed to their longest sequence, which has no effect on outputs because padding is masked.
* **Training (`train_distilbert`):**

| Parameter | Value |
|---|---|
| Optimiser | AdamW (no decay on bias and LayerNorm) |
| Learning rate | 2e-5, linear schedule, 6 % warm-up |
| Weight decay | 0.01 |
| Batch size | 32 (length-grouped shuffled batches) |
| Loss | CrossEntropyLoss (optional class weights: `class_weights` = `balanced` or `sqrt`; off in the selected model) |
| Gradient clipping | 1.0 |
| Max epochs | 3 in the executed CPU run (specification default 5; configurable) |
| Resume checkpoint | every 200 steps and at each epoch end (`checkpoint_every_steps`) |
| Early stopping | validation macro F1, patience 1 |
| Seed | 42 |

* **Data use:** gradient updates use only the train split. The checkpoint with the best validation macro F1 is
  kept. The test split is never used for selection.
* **Interrupted training resumes.** The full training state is saved to `resume_checkpoint.pt` in the output
  folder: weights, optimiser, learning-rate schedule, data order, random state and progress.
  * Re-running the same command continues from the last save, at most 200 steps back.
  * A resumed run produces the same weights and history as an uninterrupted run (checked with real data).
  * The run stops with an error if key settings (learning rate, batch size, epochs, seed, class weights, ...) differ
    from the saved run.
  * The file (about 800 MB) is deleted when training finishes.
* **Training time (CPU, 4 threads, AMD Ryzen 5 3500U):** about 4.2 s per step and 1.7 h per epoch;
  5.15 h for the selected 3-epoch run.
* **Command-line overrides** for tuning runs: `--output-dir`, `--learning-rate`, `--max-epochs`,
  `--class-weights`. Write tuning runs to their own folder so the selected model is not replaced
  (see [section 7](#7-reproducing-the-training-runs)).
* **Inference (`DistilBertPredictor`):** `model.eval()` and `torch.inference_mode()`, on CUDA if available.
  Outputs are logits, softmax probabilities, the predicted label, confidence (max probability), entropy
  `H = −Σ p log p`, normalised entropy `H / log 3`, and the top-2 margin.
* **Artefacts:**
  * `results/models/distilbert/best_model/` holds the weights, configuration and tokenizer.
  * `training_history.json` holds the per-epoch loss and metrics.
  * `training_log.txt` holds the training log.
  * `results/models/distilbert_v2/` holds the tuning run (learning rate 3e-5, square-root class weights), which was not
    selected.

## Engine C — Emoji
### Resource
**Emoji Sentiment Ranking v1.0**
* Authors: P. Kralj Novak, J. Smailović, B. Sluban, I. Mozetič, *Sentiment of Emojis*, PLoS ONE 10(12): e0144296, 2015.
* Source: CLARIN.SI, http://hdl.handle.net/11356/1048. Licence: **CC BY-SA 4.0**.
* SHA-256: `97465d4c…c201`, verified in Stage 3.
* Original format: one row per emoji (969 emojis) giving the number of tweets containing it that human
  annotators labelled negative, neutral or positive (156,941 annotated occurrences in total).
* Transformation, as in the paper: `p_c = (N_c + 1) / (N + 3)` and score `s = p_pos − p_neg`.

### Extraction and lookup
* `emoji.emoji_list` returns full sequences, keeping ZWJ families, skin tones, flags and keycaps. Single lexicon
  symbols that the library does not treat as emoji (e.g. ♥) are also matched.
* Lookup order:
  1. The exact sequence.
  2. The canonical form, with variation selectors and skin tones removed.
  3. For ZWJ sequences, the mean of the recognised components.

### Evidence features (per text)
* Counts: emoji count, unique count, repeated count, max repetition, recognised and unknown counts.
* Ratios: unknown ratio and lexicon coverage.
* Lexicon scores: mean p(pos), p(neg), p(neu) and the sentiment balance (mean score).
* Polarity: positive, negative and neutral emoji counts, and sentiment consistency (the dominant polarity's
  share of the recognised emojis).
* Status: `available`, `no_emoji` or `unrecognized_only`.

### Feature representation
`EmojiFeatureExtractor` combines two parts:
* Sparse identity and adjacent-pair counts (`E:😍`, `P:😍|😂`, log-scaled and capped).
* Standard-scaled numeric evidence features.

### Training data — deviation from the original plan
The plan was to train on TweetEval training tweets that contain emojis. **There are none.** Stage 2 found
that the TweetEval train and validation splits contain no non-ASCII characters at all; emojis were removed
from the 2013–2016 SemEval source. Only the 2017 test split contains emojis (755 tweets with recognised emojis).
Training or tuning on test data is not allowed, so the engine is trained on the resource's own human annotations:
* One weighted row per (emoji, class) with `sample_weight = N_c(emoji)`, which gives 2,336 rows.
* Features are computed with the same code used at inference time.
* The feature extractor is fitted on these rows only.

### Model selection
* Validation cannot be used for selection, because no validation tweet has emoji evidence.
* Candidates: logistic regression with C ∈ {0.25, 1, 4}, a random forest and gradient boosting.
* They are compared with 5-fold **GroupKFold grouped by emoji**, on weighted macro F1 (with log-loss as a
  secondary measure), and the best is refitted on all rows.
* Caveat: the numeric lexicon features of a held-out emoji come from the same resource, so the cross-validation
  measures how well the model generalises the lexicon evidence. Tweet-level accuracy is measured once, on the
  test split.

### Availability
* A text needs at least one recognised emoji for the engine to predict.
* Otherwise the engine returns no probabilities (NaN in batch files, `None` in the app) and label −1, and it
  gets zero fusion weight.
* A missing emoji is never treated as neutral sentiment. Texts with only unrecognised emojis are reported
  separately (`unrecognized_only`).

## Common output contract
| Column | Meaning |
|---|---|
| `sample_id`, `split`, `gold_label` | identity and ground truth (gold labels are absent at serving time) |
| `<branch>_probability_{negative,neutral,positive}` | class probabilities; `<branch>` = `vader`, `bert` or `emoji` |
| `<branch>_predicted_label` | argmax label id (−1 = emoji unavailable) |
| `<branch>_confidence` | max probability |
| `vader_threshold_label` | compound-threshold label (raw-score baseline; not the mapped prediction) |
| `bert_entropy`, `bert_normalized_entropy`, `bert_margin` | DistilBERT uncertainty measures |
| `emoji_evidence_available`, `evidence_status`, evidence columns | emoji evidence and reliability indicators |

---

# Part B — DistilBERT accuracy analysis

This part records how accurate DistilBERT is, what was tried to raise its accuracy, and how its results compare with
published work on the same benchmark. The architecture is fixed throughout: only training settings were varied.

## 1. Final results

The selected model was trained with the settings in `configs/model_config.json` (learning rate 2e-5, up to 3 epochs,
early stopping on validation macro F1). The best epoch was 3.

| Split | n | Accuracy | Macro F1 | Macro recall |
|---|---:|---:|---:|---:|
| Validation | 2,000 | **74.95 %** | 0.7333 | – |
| Test | 12,284 | **69.04 %** | 0.6886 | **0.6939** |
| Test, DAAF fusion (final system) | 12,284 | **69.23 %** | 0.6896 | 0.6953 |

The test split was used once, after the model and the fusion configuration were frozen.

## 2. Comparison with published results

TweetEval's official metric for sentiment is **macro-averaged recall** on the test split (the same 12,284 tweets).

| System | Model size | Test macro recall |
|---|---|---:|
| SemEval-2017 Task 4A winners (DataStories; BB_twtr) | task-specific | 68.1 |
| **This project: DistilBERT** | 67M parameters | **69.4** |
| **This project: DAAF fusion** | DistilBERT + VADER + emoji | **69.5** |
| BERTweet (pretrained on ~850M tweets) | 135M | 73.4 |
| TimeLM-21 / Twitter-RoBERTa (best on the TweetEval leaderboard) | 125M | 73.7 |

* DistilBERT, a general-domain model about half the size of the leaders, scores above the SemEval-2017 winners
  and within about 4 points of the best published models, which were pretrained on hundreds of millions of tweets.
* No published model reaches 80 % on this task, let alone 90 %.

Sources: Barbieri et al., *TweetEval* (Findings of EMNLP 2020), https://arxiv.org/abs/2010.12421;
Loureiro et al., *TimeLMs: Diachronic Language Models from Twitter* (ACL 2022), https://arxiv.org/abs/2202.03829;
Rosenthal et al., *SemEval-2017 Task 4: Sentiment Analysis in Twitter*, https://arxiv.org/abs/1912.00741.

## 3. Why 3-class accuracy is capped in the mid-70s

* **Ambiguous labels.** Many tweets sit on the boundary between neutral and positive or negative (mild opinions,
  news with a slant, sarcasm). Annotators disagree on these, so some labels are effectively noise that no model
  can reproduce.
* **Distribution shift between splits.** The test tweets come from SemEval-2017; train and validation come from
  the 2013–2016 editions. The class mix differs sharply:

  | Split | Negative | Neutral | Positive |
  |---|---:|---:|---:|
  | Train | 15.5 % | 45.3 % | 39.1 % |
  | Validation | 15.6 % | 43.4 % | 41.0 % |
  | Test | 32.3 % | 48.3 % | 19.3 % |

  Negative tweets are twice as frequent in test as in training. This is the main reason test accuracy (69 %)
  is lower than validation accuracy (75 %).
* **Validation noise.** With 2,000 validation tweets, a measured accuracy of 75 % has a standard error of about
  ±1 percentage point. Differences between training runs smaller than that cannot be distinguished reliably.

## 4. Tuning experiment

A second run (`results/models/distilbert_v2/`) tested two changes that keep the model as DistilBERT:

* **Higher learning rate:** 3e-5 instead of 2e-5, with up to 5 epochs (the specification default).
* **Class-weighted loss:** square-root inverse-frequency weights (Negative 1.50, Neutral 0.88, Positive 0.94),
  to counter the under-representation of negative tweets.

| Epoch | Baseline val acc | Baseline val macro F1 | v2 val acc | v2 val macro F1 |
|---|---:|---:|---:|---:|
| 1 | 73.10 % | 0.7043 | 71.95 % | 0.7056 |
| 2 | 74.15 % | 0.7265 | 74.55 % | 0.7324 |
| 3 | **74.95 %** | **0.7333** | 73.35 % | 0.7214 |

* v2 overfitted one epoch earlier: its validation loss rose from 0.634 to 0.741 in epoch 3, and early stopping ended
  the run there.
* Its best epoch (2) did not beat the baseline on validation accuracy or macro F1, so the baseline was kept.
  The rule fixed before the run was to replace the baseline only if both measures improved.
* The test split was not used to compare the two runs.

## 5. Alternative measures above 90 %

These use the existing 3-class DistilBERT predictions on the **validation** split, without retraining.
They measure different things from 3-class accuracy and must be labelled as such wherever they are quoted.

**Positive vs negative only.** Neutral tweets are left out and each remaining tweet is assigned whichever of
P(negative) and P(positive) is higher.

| Task | n | Validation accuracy |
|---|---:|---:|
| Positive vs negative (neutral tweets excluded) | 1,131 | **92.8 %** |

**Confident predictions only (selective prediction).** The model labels only the tweets it is most confident about
and returns "uncertain" for the rest.

| Coverage (share of tweets labelled) | Confidence threshold | Validation accuracy |
|---:|---:|---:|
| 100 % | – | 75.0 % |
| 80 % | ≥ 0.67 | 79.4 % |
| 60 % | ≥ 0.82 | 84.6 % |
| 50 % | ≥ 0.88 | 87.5 % |
| 40 % | ≥ 0.92 | **90.8 %** |
| 30 % | ≥ 0.95 | **92.7 %** |

* Neither figure is a 3-class accuracy on all tweets, and neither has been measured on the test split.
* A test figure for either would need the task or threshold to be fixed first and then evaluated once.

## 6. Further options (not carried out)

All keep the deployed model as DistilBERT. Expected gains are estimates, not measurements.

| Option | Expected gain (3-class) | Notes |
|---|---|---|
| Knowledge distillation from a larger tweet model | +1 to +3 points | A teacher model is used during training only. |
| Further pretraining on unlabelled tweets (domain adaptation) | +0.5 to +1.5 points | The test tweets would be excluded. |
| Label-prior adjustment for the test class mix (Saerens et al., 2002) | Possibly +1 to +2 points on test | Uses the unlabelled test tweets; must be disclosed. |
| Averaging several DistilBERTs trained with different seeds | +0.5 to +1.5 points | 3× inference cost. |

Even combined, these would be expected to reach the low-to-mid 70s on test, in line with the published ceiling
in section 2.

## 7. Reproducing the training runs

Run these from the project folder (the one containing `core/`):

```bash
# Baseline (the selected model): writes Stage_4_Sentiment_Engines/results/models/distilbert/
python core/tools/train_distilbert.py

# Tuning run v2: writes its own folder and leaves the baseline untouched
python core/tools/train_distilbert.py --output-dir Stage_4_Sentiment_Engines/results/models/distilbert_v2 \
    --learning-rate 3e-5 --max-epochs 5 --class-weights sqrt
```

Both commands resume from the last saved step if interrupted (see
[Engine B](#engine-b--distilbert)).

## Next stage

[Stage 5 — DAAF Fusion](../Stage_5_DAAF_Fusion/Stage_5_Documentation.md) combines the three engines' validation
predictions from `results/*_predictions/`.
