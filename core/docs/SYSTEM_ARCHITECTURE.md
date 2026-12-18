# System Architecture (developer reference)

The code lives in `core/src/daaf/`. Client-facing documentation is in the README and in each stage folder.

## 1. Layers
| Layer | Components | Responsibility |
|---|---|---|
| Presentation | `Stage_6_Evaluation_and_App/app.py` (Streamlit + Altair) | Input, validation messages, result cards, charts, technical panel |
| Application service | `daaf.inference.DAAFInference`, `daaf.schemas` | Load artefacts once, run the pipeline, return a validated `InferenceResult` |
| Domain logic | `preprocessing`, `vader_branch`, `bert_branch`, `emoji_branch`, `fuzzy_reliability`, `fusion` | All ML logic, implemented once |
| Data and evaluation | `data_loading`, `data_validation`, `metrics` | Dataset acquisition and integrity, metrics and calibration |
| Configuration | `config`, `core/configs/*.json` | Paths, seeds and every tunable parameter |
| Artefacts | `Stage_4_Sentiment_Engines/results/models/`, `core/data/`, `Stage_N_*/results/` | Trained models, frozen fusion configuration, stage outputs |

The six notebooks, the tests and the app import the same package. Notebooks hold orchestration, reporting and
plots, not separate ML logic.

## 2. Inference data flow
```
original text
  │ validate_input (non-empty, ≤ max_input_characters)
  ▼
prepare_text = clean_text(preprocess_tweet(text))            # identical to Stage 1+2 (asserted on all test tweets in Stage 6)
  │
  ├─► VaderEngine.score_many ─► VaderProbabilityMapper.predict_proba ─► P_v, raw scores, threshold label
  ├─► DistilBertPredictor.predict (eval mode, inference_mode, dynamic padding) ─► P_b, entropy, margin
  └─► EmojiSentimentModel.predict ─► evidence (counts, coverage, consistency, status)
                                     └─► classifier ─► P_e   (only if ≥ 1 recognised emoji)
  ▼
reliability_features(frame)  →  FuzzyReliabilitySystem.estimate  →  r_v, r_b, r_e  (r = 0 if unavailable)
  ▼
compute_dynamic_weights(r, availability, priors, γ)  →  w (sum 1 over available engines; fallback = equal)
  ▼
aggregate(P, w) = P_DAAF   →   argmax   →   InferenceResult (validated dataclasses)
```

## 3. Offline pipeline (six stages)
```
Stage 1  TweetEval (HF Hub) ──► core/data/raw/*.csv ──► Stage_1_Tweet_Preprocessing/results/*_processed.csv
Stage 2  ──► Stage_2_Data_Cleaning_EDA/results/*_clean.csv (+ quality reports, EDA)
Stage 3  ──► Stage_3_Model_Input_Preparation/results/vader_inputs, Stage_3_Model_Input_Preparation/results/model_inputs/distilbert/*.pt + tokenizer,
             Stage_3_Model_Input_Preparation/results/model_inputs/emoji/*.npz, Stage_4_Sentiment_Engines/results/models/emoji/emoji_feature_extractor.joblib
Stage 4  ──► Stage_4_Sentiment_Engines/results/models/vader/, Stage_4_Sentiment_Engines/results/models/distilbert/best_model/, Stage_4_Sentiment_Engines/results/models/emoji/emoji_classifier.joblib,
             Stage_4_Sentiment_Engines/results/* (train/validation predictions, metrics)
Stage 5  ──► Stage_5_DAAF_Fusion/results/models/fuzzy_system/{fusion,fuzzy}_config_frozen.json, Stage_5_DAAF_Fusion/results/*
Stage 6  ──► Stage_6_Evaluation_and_App/results/* (test evaluation), Stage_6_Evaluation_and_App/results/PERFORMANCE_REPORT.md
```
Data contracts between stages are CSV, JSON, PT, NPZ and joblib files keyed by `sample_id`. Every join is by
ID and is checked with `daaf.data_validation.alignment_report`.

## 4. Key interfaces
| Interface | Signature (simplified) |
|---|---|
| Preprocessing | `prepare_text(text) -> str` |
| VADER | `vader_outputs(engine, mapper, texts) -> DataFrame` |
| DistilBERT | `DistilBertPredictor().predict(texts, ids) -> DataFrame`; `train_distilbert(train_ds, val_ds) -> TrainingResult` |
| Emoji | `EmojiSentimentModel.load().predict(texts) -> DataFrame` |
| Reliability | `FuzzyReliabilitySystem(config, variant).estimate(features, availability) -> {branch: r}` |
| Fusion | `DAAFFusion.load_frozen().fuse_frame(frame, active_branches=None) -> FusionOutput` |
| Application | `DAAFInference().analyse(text) -> InferenceResult` |

## 5. Cross-cutting concerns
* **Configuration:** `core/configs/*.json`, loaded by `daaf.config.load_config`. The project root is found
  automatically or taken from `DAAF_PROJECT_ROOT`, and all paths are relative.
* **Reproducibility:** `set_seed` seeds Python, NumPy and PyTorch, and scikit-learn models receive
  `random_state`. Dataset revision, package versions and the environment are recorded in Stage 1 and 6 manifests.
* **Device handling:** CUDA is used automatically when available and the CPU otherwise. Nothing fails because
  CUDA is missing.
* **Performance:** artefacts load once (`st.cache_resource` in the app). DistilBERT runs in eval mode under
  `torch.inference_mode()` with dynamic padding. Training uses length-grouped batches with all-padding columns
  trimmed.
* **Error handling:** missing artefacts raise `FileNotFoundError` with the stage to run; the app shows a
  path-free message. Invalid input raises `InputValidationError`. Invalid fusion inputs (NaN, unnormalised
  vectors, reliabilities outside [0, 1]) raise `FusionError`.
* **Privacy:** no user text is persisted or logged, and the UI shows no file paths.
