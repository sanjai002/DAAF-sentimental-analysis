# Sentiment Analysis Using DAAF
### Dynamic Adaptive Aggregation Fusion

A working sentiment-analysis application that combines three independent engines into one
**Negative / Neutral / Positive** prediction. The engines are:

* **VADER**, a lexicon-based rule system.
* **DistilBERT**, a fine-tuned transformer.
* An **emoji sentiment model**.

For every input, a fuzzy-logic system estimates how reliable each engine is. The DAAF algorithm turns
those reliabilities into weights and fuses the engines' probabilities. A Streamlit web app shows the final
result together with each engine's prediction, reliability and weight.

> Measured results are in [docs/PERFORMANCE_REPORT.md](docs/PERFORMANCE_REPORT.md). That file is generated
> automatically from the Stage 6 outputs.

---

## 1. Objectives
* Analyse social-media and other user text with several complementary techniques instead of one model.
* Estimate, for each input, how much each technique can be trusted, and adapt its contribution.
* Ship a reproducible, tested and documented system: notebooks, a reusable package, trained models and a web app.

## 2. Main functionality
| # | Function | Where |
|---|---|---|
| 1 | Text input in a web interface, with example buttons and validation | `app.py` |
| 2 | Tweet preprocessing (URLs → `http`, mentions → `@user`) and Unicode-safe cleaning | `src/daaf/preprocessing.py` |
| 3 | VADER raw scores and train-fitted probability mapping | `src/daaf/vader_branch.py` |
| 4 | DistilBERT fine-tuning and inference (CPU or CUDA) | `src/daaf/bert_branch.py` |
| 5 | Emoji extraction, lexicon evidence, features and classifier | `src/daaf/emoji_branch.py` |
| 6 | Mamdani fuzzy reliability estimation | `src/daaf/fuzzy_reliability.py` |
| 7 | Dynamic weights and DAAF aggregation, plus baselines | `src/daaf/fusion.py` |
| 8 | End-to-end inference with a typed result | `src/daaf/inference.py`, `src/daaf/schemas.py` |
| 9 | Metrics, confusion matrices and calibration (Brier, ECE) | `src/daaf/metrics.py` |
| 10 | Automated tests | `tests/` |

## 3. System architecture
```
User text ─► Streamlit (app.py) ─► DAAFInference (src/daaf/inference.py)
                                      │  prepare_text  (Stage 1 + Stage 2 rules)
              ┌───────────────────────┼────────────────────────┐
              ▼                       ▼                        ▼
         VADER engine           DistilBERT engine          Emoji engine
   raw scores → LR mapper      softmax probabilities    lexicon evidence → classifier
              │                       │               (unavailable without emoji evidence)
              └───────────► reliability features ◄─────────────┘
                                      ▼
                     Mamdani fuzzy inference (one system per engine)
                                      ▼
            w_i = a_i·π_i·r_i^γ / Σ_j a_j·π_j·r_j^γ   (available engines only)
                                      ▼
                    P_DAAF = w_v·P_v + w_b·P_b + w_e·P_e → argmax
```
More detail: [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md).

## 4. The three engines
| Engine | Input | Output | Notes |
|---|---|---|---|
| **VADER** | cleaned text (case, punctuation and emojis kept) | `pos/neg/neu/compound` plus 3-class probabilities | Compound thresholds ±0.05 give the baseline label. A multinomial logistic regression fitted on the train split maps the raw scores to probabilities. |
| **DistilBERT** | `distilbert-base-uncased`, max 128 tokens | softmax probabilities, confidence, entropy, top-2 margin | AdamW, lr 2e-5, batch 32, early stopping on validation macro F1 |
| **Emoji** | emoji sequences found with the `emoji` library | 3-class probabilities, or **unavailable** | Uses the Emoji Sentiment Ranking v1.0 lexicon (Kralj Novak et al., 2015, CC BY-SA 4.0). A text without recognised emojis gets no prediction and zero weight. |

Full documentation: [docs/MODEL_DOCUMENTATION.md](docs/MODEL_DOCUMENTATION.md).

## 5. The DAAF algorithm
1. **Reliability features** are computed for each engine and scaled to [0, 1]:
   * VADER: confidence, |compound|, polarity gap, consistency.
   * DistilBERT: confidence, 1 − normalised entropy, top-2 margin.
   * Emoji: confidence, evidence count, lexicon coverage, polarity consistency, polarity strength.
   * Optionally, cross-engine agreement.
2. **Mamdani fuzzy inference** runs separately for each engine:
   * Inputs are fuzzified with triangular and trapezoidal membership functions (Low / Medium / High).
   * Rules combine with min (AND) and max (OR).
   * Implication uses min, aggregation uses max.
   * The output is defuzzified as a centroid, giving the reliability **r_i ∈ [0, 1]**.
3. **Dynamic weights:** `w_i = a_i·π_i·r_i^γ / (Σ_j a_j·π_j·r_j^γ + ε)`.
   * `a_i` is 1 if the engine is available and 0 otherwise.
   * With π = 1 and γ = 1 this is the plain rule `w_i = r_i / Σ r_j`.
   * π and γ are selected on validation data and then frozen.
   * If every reliability is negligible, the fallback gives equal weights over the available engines.
4. **Aggregation:** `P_DAAF = Σ_i w_i·P_i`, and the final sentiment is `argmax P_DAAF`.

Details, rule tables and invariants: [docs/DAAF_IMPLEMENTATION.md](docs/DAAF_IMPLEMENTATION.md).

## 6. Dataset
* **TweetEval, sentiment configuration**, loaded with `load_dataset("cardiffnlp/tweet_eval", "sentiment")`.
* The official splits are kept: train 45,615, validation 2,000, test 12,284, matching the reference counts.
* Labels: 0 Negative, 1 Neutral, 2 Positive. This class order is used everywhere.
* Stable IDs (`train_000001` …) follow every record through all six stages. No record is removed.
* **Finding:** the train and validation splits contain no emoji characters at all; only the test split does.
  The emoji engine is therefore trained on the human annotations in the Emoji Sentiment Ranking resource, and
  the test split is used only for the final evaluation. See [docs/MODEL_DOCUMENTATION.md](docs/MODEL_DOCUMENTATION.md#engine-c--emoji).

## 7. Project structure
```
app.py                     Streamlit frontend
notebooks/                 DAAF_Stage_1 … DAAF_Stage_6 (executed, with outputs)
src/daaf/                  reusable package (config, preprocessing, data_loading, data_validation,
                           vader_branch, bert_branch, emoji_branch, fuzzy_reliability, fusion,
                           inference, schemas, metrics, utils)
configs/                   project, preprocessing, model, emoji, fuzzy and fusion configuration (JSON)
data/raw/                  cached TweetEval CSVs + provenance manifest
data/model_inputs/         tokenised tensors and emoji feature matrices (Stage 3)
data/resources/            Emoji Sentiment Ranking v1.0, NLTK VADER lexicon
models/                    vader/ distilbert/ emoji/ fuzzy_system/  (trained / frozen artefacts)
                           distilbert_v2/ (tuning run, not selected)
outputs/stage_1 … stage_6/ stage outputs, reports and figures
presentations/             DAAF_Stage_1.pptx … DAAF_Stage_6.pptx
tests/                     pytest suite
docs/                      project documentation and performance report
scripts/                   notebook builders, training script, report and presentation generators
```
The stage datasets are written once, to `outputs/stage_N/`. The `data/processed` and `data/cleaned` folders
explain where to find them, so the CSVs are not duplicated.

## 8. Technology stack
Python 3.11 · pandas · NumPy · SciPy · scikit-learn · PyTorch · Hugging Face Transformers and Datasets ·
NLTK (VADER) · emoji · Streamlit and Altair · Matplotlib and Seaborn · JupyterLab · pytest · python-pptx.
Exact versions are pinned in `requirements.txt`.

## 9. Installation
```bash
python -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```
* Python 3.11 is recommended; 3.10–3.12 are supported.
* `requirements.txt` also installs the `daaf` package in editable mode.
* For a CUDA GPU, install the matching PyTorch build first (see https://pytorch.org).

Full guide: [docs/INSTALLATION.md](docs/INSTALLATION.md).

## 10. Dataset acquisition
No manual download is needed. The Stage 1 notebook downloads TweetEval once, the first time it runs, and caches
it in `data/raw/`. The emoji lexicon is included in `data/resources/emoji_lexicon/`, and its SHA-256 checksum is
verified in Stage 3. The NLTK VADER lexicon is downloaded automatically into `data/resources/nltk_data/`.

## 11. Notebook execution order
Run the notebooks in order. Each one reads only the previous stages' outputs.

| Stage | Notebook | Produces |
|---|---|---|
| 1 | `DAAF_Stage_1_Tweet_Preprocessing.ipynb` | processed splits, manifest |
| 2 | `DAAF_Stage_2_Data_Cleaning_EDA.ipynb` | cleaned splits, quality reports, EDA charts |
| 3 | `DAAF_Stage_3_Model_Input_Preparation.ipynb` | VADER inputs, tokenised tensors, emoji features |
| 4 | `DAAF_Stage_4_Individual_Branches.ipynb` | trained engines, validation predictions and metrics |
| 5 | `DAAF_Stage_5_DAAF_Fusion.ipynb` | fuzzy reliability, fusion comparisons, ablations, frozen configuration |
| 6 | `DAAF_Stage_6_Evaluation_Integration.ipynb` | final test evaluation, calibration, error analysis, runtime, report |

```bash
jupyter lab                     # interactive
# or headless:
cd notebooks && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 DAAF_Stage_1_Tweet_Preprocessing.ipynb
```

## 12. Model training
* **VADER mapper and emoji classifier:** trained inside the Stage 4 notebook in seconds.
* **DistilBERT:** fine-tuning takes several hours on a CPU (about 1.7 h per epoch on a 4-core laptop CPU;
  5.15 h for the selected 3-epoch run) and minutes on a GPU. Run it headless with:
  ```bash
  python scripts/train_distilbert.py        # same train_distilbert() function as the notebook
  ```
  The script writes `models/distilbert/best_model/`. Stage 4 then reuses that checkpoint
  (`reuse_existing_checkpoint: true` in `configs/model_config.json`). Set it to `false` to retrain inside
  the notebook.
* **Interrupted training resumes.** Training state is saved every 200 steps and at each epoch end to
  `models/distilbert/resume_checkpoint.pt`. Re-run the same command to continue. Keep the laptop plugged in and
  awake, because a suspend pauses training (see Troubleshooting).
* **Tuning runs** take `--output-dir`, `--learning-rate`, `--max-epochs` and `--class-weights`. Write them to a
  separate folder so the selected model is kept. The tuning experiment and its results are in
  [docs/ACCURACY_ANALYSIS.md](docs/ACCURACY_ANALYSIS.md).
* The executed run used `max_epochs = 3` because of the CPU-only budget. The specification default is 5;
  change it in `configs/model_config.json` when training on a GPU. Early stopping on validation macro F1
  stays active either way.

## 13. Fusion implementation
* All fusion code is in `src/daaf/fusion.py` (`DAAFFusion`), and the fuzzy systems are in `src/daaf/fuzzy_reliability.py`.
* Stage 5 selects the fuzzy variant, γ and the VADER prior on validation. It then writes
  `models/fuzzy_system/fusion_config_frozen.json` and `fuzzy_config_frozen.json`.
* Stage 6 and the app only read these frozen files.

## 14. Running the web application
```bash
streamlit run app.py
```
Then open the URL Streamlit prints (usually http://localhost:8501).
* The engines load once per process (`st.cache_resource`).
* Text is analysed in memory and is **never stored or logged**.
* The maximum input length is set in `configs/project_config.json` (`app.max_input_characters`).

User guide: [docs/USER_GUIDE.md](docs/USER_GUIDE.md).

## 15. Performance evaluation
Stage 6 evaluates every system once on the official test split, with macro F1 as the primary metric:
* VADER, DistilBERT and the emoji engine (the emoji engine only on tweets with emoji evidence).
* Equal, fixed and confidence-based fusion.
* DAAF.

It also reports per-class scores, confusion matrices, Brier score, ECE, reliability diagrams, an error
analysis, runtime and memory. Results: [docs/PERFORMANCE_REPORT.md](docs/PERFORMANCE_REPORT.md).

Headline results: DistilBERT reaches **74.95 %** validation accuracy and **69.0 %** test accuracy; DAAF reaches
**69.2 %** test accuracy. On TweetEval's official metric (test macro recall), DistilBERT scores 69.4. That is above the
SemEval-2017 winners (68.1) and below the best published tweet-pretrained models (73.4–73.7). For the comparison,
the accuracy ceiling, the tuning experiment, and alternative measures above 90 % (positive vs negative only;
confident predictions only), see [docs/ACCURACY_ANALYSIS.md](docs/ACCURACY_ANALYSIS.md).

## 16. Testing
```bash
python -m pytest -q
```
The suite covers:
* Preprocessing and Unicode handling.
* Data integrity and ID alignment.
* The VADER, DistilBERT and emoji engines.
* Fuzzy inference, including a cross-check against scikit-fuzzy.
* Fusion invariants.
* End-to-end inference, as used by the frontend.

Tests that need trained models are skipped, not failed, until Stages 1–5 have been run.

## 17. Troubleshooting
| Symptom | Fix |
|---|---|
| App says model artefacts are missing | Run Stages 1–5 (or `scripts/train_distilbert.py`, then Stages 4–5). |
| `load_dataset` fails | Check your internet connection for the first download. The repository ID must be `cardiffnlp/tweet_eval`. |
| DistilBERT training is very slow or the system freezes | It needs about 2 GB of free RAM. Close memory-heavy programs, lower `cpu_threads`, or use a GPU. |
| Training stopped after a reboot, crash or suspend | Run the same command again; it resumes from `resume_checkpoint.pt`. On Linux, prevent sleep, including on lid close, with `systemd-inhibit --what=sleep:idle:handle-lid-switch python scripts/train_distilbert.py`. A low-battery suspend cannot be blocked, so keep the charger connected. |
| `LookupError: vader_lexicon` | Allow one-time network access, or copy NLTK's `vader_lexicon.zip` to `data/resources/nltk_data/sentiment/`. |
| CUDA not used | Install a CUDA build of PyTorch. CPU execution is fully supported. |
| Notebook cannot import `daaf` | Run `pip install -e .` from the project root, or start Jupyter from the project root. |

## 18. Known limitations
* TweetEval train and validation contain no emojis, so:
  * The emoji engine learns from lexicon annotations, not from TweetEval tweets.
  * Its fusion prior cannot be tuned.
  * Its tweet-level quality is measured only on the emoji-bearing test tweets.
* The fusion parameters and DistilBERT early stopping share the same 2,000-tweet validation split.
* VADER and the 2015 emoji lexicon have fixed vocabularies. Newer emojis (e.g. 🙄, 🫠) are reported as
  unrecognised and are never guessed.
* Sarcasm, irony, mixed sentiment and domain shift remain hard for all three engines.
* 3-class accuracy on TweetEval is capped in the mid-70s by ambiguous labels and by the different class mix of
  the test split (32 % negative vs 15.5 % in training). No published model exceeds about 74 % macro recall on this
  task. See [docs/ACCURACY_ANALYSIS.md](docs/ACCURACY_ANALYSIS.md).
* Confidence and reliability are estimates. Neither guarantees that a prediction is correct.

## Credits and licences
* TweetEval: Barbieri et al., *TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification*
  (Findings of EMNLP 2020). The data comes from SemEval-2017 Task 4.
* Emoji Sentiment Ranking v1.0: P. Kralj Novak, J. Smailović, B. Sluban, I. Mozetič, *Sentiment of Emojis*,
  PLoS ONE 10(12): e0144296, 2015. CLARIN.SI http://hdl.handle.net/11356/1048, licensed **CC BY-SA 4.0**.
* VADER: C. J. Hutto and E. Gilbert, ICWSM 2014 (via NLTK).
* DistilBERT: V. Sanh et al., 2019 (`distilbert-base-uncased`, Apache-2.0).
