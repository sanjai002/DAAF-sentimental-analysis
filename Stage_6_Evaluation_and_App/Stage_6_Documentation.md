# Stage 6 — Final Evaluation and the Sentiment App

Stage 6 brings the whole project together:

1. **The notebook** evaluates the frozen system once on the official test split (12,284 tweets) and compares
   DAAF with each engine on its own and with simpler fusion methods.
2. **The app** (`app.py`) is the working product. You type or paste a comment, and it returns the sentiment,
   **Positive, Neutral or Negative**, with a score for each of the three.

## In this folder

| File | What it is |
|---|---|
| `app.py` | **The sentiment app.** Start it as shown below. |
| `Stage_6_Evaluation_and_App.ipynb` | The final evaluation notebook. Run it to produce everything in `results/`. |
| `Stage_6_Documentation.md` | This document. |
| `Stage_6_Presentation.pptx` | Slides summarising the stage, the final results and the app. |
| `results/` | Files written by the notebook, including the full performance report. |

---

## Part A — Using the app

### Starting it

With the project's environment active (see the [README](../README.md#2-setup-once)), run from the project folder:

```bash
streamlit run Stage_6_Evaluation_and_App/app.py
```

Your browser opens the app (usually at http://localhost:8501). The first analysis takes a few seconds while the
models load; after that, each analysis takes well under a second.

The app uses the trained models from Stage 4 and the frozen configuration from Stage 5. Both are included in the
project, so the app works without running the notebooks first.

### Analysing a comment

1. Type or paste text into **Text to analyse**: a sentence, a review, or a tweet with hashtags, mentions, links
   and emojis. The limit is 1,000 characters.
2. Press **Analyse Sentiment**.
3. **Clear** empties the box. The **example buttons** fill in a sample text and analyse it immediately.

### Reading the result

* **Final sentiment:** the large coloured label shows **Positive** (blue), **Neutral** (grey) or **Negative**
  (red).
* **The three scores:** the bar chart under it shows the probability of each sentiment. The three bars add up to
  100 %, and the label is the highest bar.
* **Engine cards:** what each engine on its own concluded.
  * **VADER** shows its raw word-based scores and its probabilities.
  * **DistilBERT** shows its probabilities, its confidence, and how decisive it is (entropy).
  * **Emoji** lists the emojis it found and whether they are positive, negative or neutral. If the text has no
    recognised emoji, the card says so and the emoji engine is left out of the decision.
* **DAAF fusion section:** how reliable each engine was for this text, and its weight in the final result. The
  weights of the engines used always add up to 100 %.
* **Technical details** (expandable): the cleaned text, the fusion formula and settings, the fuzzy rules that
  fired, and the time spent on each step.

### Privacy

Text is processed in memory only. The app does not store, log or send it anywhere.

### Tips and limitations

* Sarcasm ("Great, another delay…"), irony and mixed opinions are hard for every engine. Treat the result as an
  estimate.
* Very new emojis may not be in the 2015 emoji lexicon. They are shown as unrecognised and ignored.
* Confidence and reliability show how sure the system is. They do not guarantee the answer is right.

---

## Part B — The final evaluation notebook

### How to run

Run Stages 1–5 first, then open `Stage_6_Evaluation_and_App.ipynb` and choose **Run All**. It takes about
15 minutes on a laptop CPU. At the end it writes the full performance report to `results/PERFORMANCE_REPORT.md`.

### Input

* Stage 2 test split: `Stage_2_Data_Cleaning_EDA/results/test_clean.csv`.
* Trained engines: `Stage_4_Sentiment_Engines/results/models/`.
* Frozen DAAF configuration: `Stage_5_DAAF_Fusion/results/models/fuzzy_system/`.

Nothing is tuned in this stage. The test split is used once, after every setting was frozen.

### What the notebook does

1. Runs every system on the 12,284 test tweets through the same inference code the app uses. It also checks
   that the app's text preparation matches Stages 1–2 on every test tweet.
2. Computes accuracy, precision, recall and F1 per system and per class, with confusion matrices.
3. Measures calibration: Brier score, expected calibration error (ECE) and reliability diagrams.
4. Analyses errors (sarcasm, negation, mixed sentiment and others) with examples.
5. Measures runtime and memory.
6. Writes the performance report.

### Results (`results/`)

| File or folder | Content |
|---|---|
| `PERFORMANCE_REPORT.md` | **The full performance report**, generated from the files below. |
| `final_test_metrics.csv`, `final_performance_report.json` | Test metrics for every system. |
| `confusion_matrix_*.csv` | Test confusion matrices per system. |
| `calibration_metrics.csv` | Brier score and ECE per system. |
| `reliability_and_weights_test.csv` | Per-tweet reliabilities and weights on test. |
| `test_predictions.csv` | Every system's prediction for every test tweet. |
| `error_analysis.csv`, `error_examples.csv` | Error categories with examples. |
| `runtime_performance.json` | Load time, time per text, memory. |
| `figures/` | Confusion matrices, F1 comparison, calibration, weights and reliability charts. |

### Final test results

| System | Test accuracy | Macro F1 |
|---|---:|---:|
| VADER | 55.95 % | 0.533 |
| DistilBERT | 69.04 % | 0.689 |
| Equal-weight fusion | 68.89 % | 0.684 |
| Fixed-weight fusion | 69.21 % | 0.690 |
| Confidence-based dynamic fusion | 69.06 % | 0.688 |
| **DAAF (final system)** | **69.23 %** | **0.690** |
| Emoji (only the 755 tweets with emoji evidence) | 53.25 % | 0.441 |

* DAAF scores **69.5** on TweetEval's official metric (test macro recall). That is above the SemEval-2017
  competition winners (68.1) and below the best published models pretrained on tweets (73.4–73.7). See
  `Stage_4_Sentiment_Engines/Stage_4_Documentation.md`, part B.
* Test accuracy is lower than validation accuracy (about 75 %) because the test split has twice the share of
  negative tweets (32 % vs 15.5 % in training).
* DAAF's gain over DistilBERT alone is within statistical noise on this dataset. The emoji engine changed 63 DAAF
  predictions on the 755 test tweets with emoji evidence: 37 became correct and 20 became wrong.

---

## How the app reaches a decision

```
your text
  │ check: not empty, at most 1,000 characters
  ▼
prepare the text (exactly as in Stages 1–2)
  │
  ├─► VADER      → word-based scores → probabilities
  ├─► DistilBERT → probabilities, confidence, uncertainty
  └─► Emoji      → emoji evidence → probabilities (only if a recognised emoji is present)
  ▼
fuzzy reliability score for each engine (0 to 1)
  ▼
weights from the reliabilities (engines not available get 0)
  ▼
weighted average of the probabilities → Positive / Neutral / Negative scores → highest score wins
```

The app calls `daaf.inference.DAAFInference` in `core/src/daaf/`, the same code the notebooks use.
