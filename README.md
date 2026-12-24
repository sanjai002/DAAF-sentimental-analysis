# Sentiment Analysis Using DAAF
### Dynamic Adaptive Aggregation Fusion

This project classifies a comment, review or tweet as **Positive, Neutral or Negative** and gives a score for each
of the three. It combines three independent sentiment engines:

* **VADER**, a word-based lexicon and rule system.
* **DistilBERT**, a transformer model fine-tuned on 45,615 labelled tweets.
* An **emoji model**, which reads the sentiment of emojis.

For every input, a fuzzy-logic system estimates how reliable each engine is, and DAAF weights the engines
accordingly. A web app shows the result.

The project is organised as **six stages**, one folder each. Run them in order, one at a time, or go straight to
Stage 6 to use the finished app.

---

## 1. Project layout

```
README.md                          ← start here
requirements.txt                   ← Python packages
Stage_1_Tweet_Preprocessing/
Stage_2_Data_Cleaning_EDA/
Stage_3_Model_Input_Preparation/
Stage_4_Sentiment_Engines/         ← results/models/ holds the trained models
Stage_5_DAAF_Fusion/               ← results/models/ holds the frozen fusion settings
Stage_6_Evaluation_and_App/        ← app.py is the sentiment app
core/                              ← shared code, settings and dataset (no need to open it)
```

Every stage folder contains the same four things:

| Item | What it is |
|---|---|
| `Stage_N_<name>.ipynb` | The stage's notebook. **Run All** produces the stage's results. |
| `Stage_N_Documentation.md` | What the stage does, how to run it, and what its results mean. |
| `Stage_N_Presentation.pptx` | Slides for the stage. |
| `results/` | Everything the notebook writes. It is already filled from a complete run, so you can read the results without running anything. |

Stage 6 also contains `app.py`, the sentiment app.

The `core/` folder holds what all stages share:

| Folder | Content |
|---|---|
| `core/src/daaf/` | The Python package with all processing and model code. The notebooks and the app import it. |
| `core/configs/` | Settings: paths, preprocessing rules, model and fusion parameters. |
| `core/data/` | The TweetEval dataset (`raw/`) and the emoji and VADER lexicons (`resources/`). |
| `core/tests/` | Automated tests. |
| `core/docs/` | Developer reference: system architecture and module interfaces. |
| `core/tools/` | Developer tools: notebook and slide generators, the headless DistilBERT training script. |
| `core/archive/` | Earlier drafts, slides and run logs, kept for reference. |

---

## 2. Setup (once)

**Requirements:** Python 3.11 (3.10–3.12 work), about 3 GB of free disk space and 4 GB of RAM. A GPU is optional;
everything runs on a normal laptop CPU.

From the project folder:

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate

# 2. Install the packages (CPU-only PyTorch; smaller download)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# 3. Check the installation
python -m pytest -q core/tests
```

* **Slow start-up?** Keep the environment on an SSD. If the project folder is on a hard disk, run
  `python -m venv ~/.venvs/daaf && ln -s ~/.venvs/daaf .venv` in place of the first command in step 1 (Linux/macOS).
* For an NVIDIA GPU, install a CUDA build of PyTorch from https://pytorch.org first, then
  `python -m pip install -r requirements.txt`.
* `requirements.txt` also installs the project's `daaf` package from `core/src/`.
* Open the notebooks with JupyterLab (`jupyter lab`) or VS Code, using this environment's Python as the kernel.

---

## 3. Run the stages one by one

Open each stage's notebook and choose **Run All**. Each stage reads only the results of the stages before it.
Times are for a 4-core laptop CPU.

| Stage | What it does | Main results | Time |
|---|---|---|---|
| **1. Tweet Preprocessing** | Loads TweetEval and normalises links and mentions | Processed tweets per split | ~2 min |
| **2. Data Cleaning and EDA** | Cleans encoding problems, flags duplicates, explores the data | Clean tweets, quality reports, charts | ~5 min |
| **3. Model Input Preparation** | Prepares inputs for the three engines | Token tensors, emoji features | ~5 min |
| **4. Sentiment Engines** | Trains and evaluates VADER, DistilBERT and the emoji engine | Trained models, validation results | ~1 h* |
| **5. DAAF Fusion** | Builds the fuzzy reliability systems, tunes and freezes the fusion | Frozen DAAF configuration | ~5 min |
| **6. Evaluation and App** | Evaluates the final system once on the test split | Test results, performance report | ~15 min |

\* Stage 4 reuses the trained DistilBERT model included in `Stage_4_Sentiment_Engines/results/models/`. Retraining
it from scratch takes about 5 hours on a CPU; see the Stage 4 documentation.

The first run of Stages 1 and 3 downloads the dataset and the DistilBERT tokenizer (internet needed once).

---

## 4. Use the app

```bash
streamlit run Stage_6_Evaluation_and_App/app.py
```

The app opens in your browser. Type or paste a comment and press **Analyse Sentiment**. It shows:

* the final sentiment: **Positive**, **Neutral** or **Negative**;
* a score (probability) for each of the three, adding up to 100 %;
* what each engine concluded, how reliable it was for this text, and its weight in the final result.

The trained models are included, so the app works without running the notebooks first. A full guide is in
[Stage 6 documentation](Stage_6_Evaluation_and_App/Stage_6_Documentation.md#part-a--using-the-app).

---

## 5. Results

| | Validation (2,000 tweets) | Test (12,284 tweets) |
|---|---:|---:|
| DistilBERT accuracy | 74.95 % | 69.04 % |
| **DAAF (final system) accuracy** | 74.80 % | **69.23 %** |
| DAAF macro F1 | 0.732 | 0.690 |

* On TweetEval's official metric (test macro recall), DAAF scores **69.5**. That is above the SemEval-2017
  competition winners (68.1) and below the best published models pretrained on tweets (73.4–73.7).
* Test accuracy is lower than validation because the test split has twice the share of negative tweets.
* The full report is in
  [Stage_6_Evaluation_and_App/results/PERFORMANCE_REPORT.md](Stage_6_Evaluation_and_App/results/PERFORMANCE_REPORT.md).
  The accuracy analysis, including the published comparison, is in the
  [Stage 4 documentation](Stage_4_Sentiment_Engines/Stage_4_Documentation.md#part-b--distilbert-accuracy-analysis).

---

## 6. How it works

```
your text ─► prepare text (Stage 1 + 2 rules)
              ├─► VADER       ─► probabilities ─┐
              ├─► DistilBERT  ─► probabilities ─┼─► fuzzy reliability per engine (0–1)
              └─► Emoji model ─► probabilities ─┘      (emoji engine only if a recognised emoji is present)
                                                  ▼
                       weights w_i = a_i·π_i·r_i^γ / Σ_j a_j·π_j·r_j^γ   (a_i = 1 if engine available)
                                                  ▼
                       P = w_VADER·P_VADER + w_BERT·P_BERT + w_Emoji·P_Emoji  →  highest score wins
```

Design principles:

* **One implementation.** The notebooks, tests and app all use the same `daaf` package, so the app runs exactly
  the code that was evaluated.
* **No tweet removed.** All 59,899 tweets keep stable IDs through all six stages; duplicates are flagged, not
  deleted.
* **Missing evidence is not neutral.** A text without emojis leaves the emoji engine out (weight 0); it is never
  treated as "neutral emoji sentiment".
* **The test split is used once**, in Stage 6, after every model and setting was frozen.

Each stage's documentation explains its part in detail.

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| A notebook cannot import `daaf` | Install the requirements (section 2), and use this environment's Python as the notebook kernel. |
| A notebook says a file from an earlier stage is missing | Run the earlier stages first, in order. |
| The app says the models are missing | `Stage_4_Sentiment_Engines/results/models/` and `Stage_5_DAAF_Fusion/results/models/` must be present. Re-run Stages 4–5 if they were deleted. |
| Dataset download fails | Stage 1 needs internet once. The dataset ID is `cardiffnlp/tweet_eval`. |
| `LookupError: vader_lexicon` | Allow internet access once, or copy NLTK's `vader_lexicon.zip` to `core/data/resources/nltk_data/sentiment/`. |
| DistilBERT training is very slow or the computer freezes | It needs about 2 GB of free RAM. Close other programs, or use a GPU. |
| Training stopped after a crash, reboot or sleep | Run the same command again; it continues from its last save. Keep the laptop plugged in and awake. |
| CUDA is not used | Install a CUDA build of PyTorch. The CPU is fully supported. |

---

## 8. Known limitations

* 3-class accuracy on TweetEval is limited to the mid-70s by ambiguous labels and by the different class mix of
  the test split. No published model exceeds about 74 % macro recall on this task.
* TweetEval's train and validation splits contain no emojis. The emoji engine therefore learns from the emoji
  lexicon's own annotations, and its quality on tweets is measured only on the 755 test tweets with emojis.
* Fusion settings and DistilBERT early stopping share the same 2,000-tweet validation split.
* Sarcasm, irony and mixed sentiment remain hard for all three engines.
* Confidence and reliability are estimates; neither guarantees that a prediction is correct.

---

## Credits and licences

* **TweetEval:** F. Barbieri et al., *TweetEval: Unified Benchmark and Comparative Evaluation for Tweet
  Classification*, Findings of EMNLP 2020. Data from SemEval-2017 Task 4.
* **Emoji Sentiment Ranking v1.0:** P. Kralj Novak, J. Smailović, B. Sluban, I. Mozetič, *Sentiment of Emojis*,
  PLoS ONE 10(12): e0144296, 2015. CLARIN.SI http://hdl.handle.net/11356/1048, licence **CC BY-SA 4.0**.
* **VADER:** C. J. Hutto and E. Gilbert, ICWSM 2014 (via NLTK).
* **DistilBERT:** V. Sanh et al., 2019 (`distilbert-base-uncased`, Apache-2.0).
* Built with Python 3.11, pandas, NumPy, scikit-learn, PyTorch, Hugging Face Transformers and Datasets, NLTK,
  emoji, Streamlit, Altair, Matplotlib and Seaborn.
