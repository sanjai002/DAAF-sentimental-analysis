# Model Documentation

All engines output probabilities in the fixed class order **[Negative, Neutral, Positive]** (label ids 0, 1, 2).
Measured performance is in [PERFORMANCE_REPORT.md](PERFORMANCE_REPORT.md). DistilBERT's accuracy, the tuning experiment
and the comparison with published results are in [ACCURACY_ANALYSIS.md](ACCURACY_ANALYSIS.md).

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
  * Coefficients are stored in `models/vader/vader_probability_mapper_info.json`.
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
  (see [ACCURACY_ANALYSIS.md](ACCURACY_ANALYSIS.md#7-reproducing-the-runs)).
* **Inference (`DistilBertPredictor`):** `model.eval()` and `torch.inference_mode()`, on CUDA if available.
  Outputs are logits, softmax probabilities, the predicted label, confidence (max probability), entropy
  `H = −Σ p log p`, normalised entropy `H / log 3`, and the top-2 margin.
* **Artefacts:**
  * `models/distilbert/best_model/` holds the weights, configuration and tokenizer.
  * `training_history.json` holds the per-epoch loss and metrics.
  * `training_log.txt` holds the training log.
  * `models/distilbert_v2/` holds the tuning run (learning rate 3e-5, square-root class weights), which was not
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
