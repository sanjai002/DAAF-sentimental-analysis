# Stage 3 — Model Input Preparation and Feature Engineering

Stage 3 turns the cleaned text into the three inputs the sentiment engines need: text for VADER, token tensors
for DistilBERT and emoji features for the emoji engine. No sentiment model is trained here. The only thing
fitted is the emoji feature extractor (its vocabulary and scaling), and it is fitted on the training split only.

## In this folder

| File | What it is |
|---|---|
| `Stage_3_Model_Input_Preparation.ipynb` | The notebook. Run it to produce everything in `results/`. |
| `Stage_3_Documentation.md` | This document. |
| `Stage_3_Presentation.pptx` | Slides summarising the stage and its results. |
| `results/` | Files written by the notebook. |

## How to run

Run Stages 1–2 first, then open `Stage_3_Model_Input_Preparation.ipynb` and choose **Run All**. It takes a few
minutes. The first run downloads the DistilBERT tokenizer (internet needed once).

## Input

* `Stage_2_Data_Cleaning_EDA/results/*_clean.csv`, column `clean_text`.
* **Emoji Sentiment Ranking v1.0**, included in `core/data/resources/emoji_lexicon/`. Its checksum is verified.
  Source: P. Kralj Novak, J. Smailović, B. Sluban, I. Mozetič, *Sentiment of Emojis*, PLoS ONE 10(12):
  e0144296, 2015. CLARIN.SI http://hdl.handle.net/11356/1048, licence CC BY-SA 4.0.

## What the notebook does

**A. VADER input.** VADER receives `clean_text` unchanged, because it uses capital letters, punctuation and
emoticons as sentiment signals.

**B. DistilBERT tokenisation.** The `distilbert-base-uncased` tokenizer converts each tweet to at most 128 tokens.
Tweets average 29 tokens and none is cut off. The tokenizer finds no unknown tokens in train or validation.

**C. Emoji evidence and features.**
* Emojis are extracted as whole sequences, so family, skin-tone and flag emojis stay intact. Each is looked up
  in the emoji lexicon, which gives the share of human-annotated tweets with that emoji that were negative,
  neutral or positive.
* Per tweet, the evidence features are the counts of emojis found and recognised, lexicon coverage, the
  average sentiment score and polarity consistency.
* Each tweet gets an evidence status:
  * `available`: at least one recognised emoji. The emoji engine can predict.
  * `no_emoji`: no emoji. This means **no evidence**, not neutral sentiment.
  * `unrecognized_only`: emojis present, but none is in the lexicon.

**D. Training data for the emoji engine.** TweetEval's train and validation splits contain no emojis (see
Stage 2), and the test split may not be used for training. The emoji engine is therefore trained on the human
annotations inside the lexicon itself: one weighted row per emoji and class, 969 emojis and 156,941 annotated
occurrences.

**E. Cross-branch alignment.** All three inputs are checked to line up by tweet ID, not by row position.

## Results (`results/`)

| File | Content |
|---|---|
| `vader_inputs/` | VADER input CSV per split. |
| `model_inputs/distilbert/` | Token tensors per split (`*_tokenized.pt`) and the tokenizer. |
| `model_inputs/emoji/` | Sparse emoji feature matrices per split, and the emoji engine's training matrix. |
| `emoji_features/` | Per-tweet emoji evidence (readable CSV). |
| `emoji_lexicon_processed.csv`, `emoji_resource_manifest.json` | Processed lexicon and its source and checksum. |
| `distilbert_input_config.json`, `feature_config.json` | Tokenisation settings and feature definitions, with token statistics. |
| `data_alignment_report.csv` | Alignment check across the three inputs. |
| `emoji_evidence_overview.png` | Chart of emoji evidence per split. |

The fitted emoji feature extractor is saved with the other models, in
`Stage_4_Sentiment_Engines/results/models/emoji/`.

## Key findings

* All three inputs are aligned for all 59,899 tweets.
* Emoji evidence exists only in the test split: 755 test tweets have recognised emojis, and 78 have only
  unrecognised ones. For the other 11,451 test tweets, the emoji engine is marked unavailable and takes no part
  in the fused decision.

## Next stage

[Stage 4 — Sentiment Engines](../Stage_4_Sentiment_Engines/Stage_4_Documentation.md) trains the three engines on
these inputs.
