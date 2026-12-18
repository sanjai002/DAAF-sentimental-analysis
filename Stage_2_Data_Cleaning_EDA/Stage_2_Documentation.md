# Stage 2 — Data Cleaning and Exploratory Data Analysis

Stage 2 cleans the Stage 1 text so that every engine receives readable, consistent input, and explores the data
with quality checks and charts. Cleaning fixes encoding problems; it does not remove content that carries
sentiment. No tweet is deleted: duplicates are flagged for inspection, not removed.

## In this folder

| File | What it is |
|---|---|
| `Stage_2_Data_Cleaning_EDA.ipynb` | The notebook. Run it to produce everything in `results/`. |
| `Stage_2_Documentation.md` | This document. |
| `Stage_2_Presentation.pptx` | Slides summarising the stage and its results. |
| `results/` | Files written by the notebook. |

## How to run

Run Stage 1 first, then open `Stage_2_Data_Cleaning_EDA.ipynb` and choose **Run All**. It takes a few minutes
and needs no internet access.

## Input

`Stage_1_Tweet_Preprocessing/results/{train,validation,test}_processed.csv`.

## What the notebook does

1. **Checks data quality before cleaning:** missing values, empty texts, encoding problems.
2. **Cleans the text** (`daaf.preprocessing.clean_text`, also used by the final app):
   * Decodes literal escape sequences left in TweetEval by an earlier export (`’` → ’, `\"` → ").
   * Decodes HTML entities (`&amp;` → &) and removes HTML tags.
   * Applies canonical Unicode normalisation (NFC) and removes invisible and control characters. Emoji joiners,
     skin-tone modifiers and variation selectors are kept, so emoji sequences stay intact.
   * Keeps hashtags, capitalisation, punctuation and the double quotes that are part of the source text.
3. **Analyses duplicates and overlaps.** Duplicate tweets within a split and identical tweets across splits are
   flagged, including duplicates with conflicting labels. Optional training-set deduplication is available in the
   configuration but is off by default.
4. **Validates** that IDs, labels and splits are unchanged after cleaning.
5. **Explores the data** with charts: class balance, text lengths, vocabulary, emojis and hashtags, missing values
   and duplicates.

## Results (`results/`)

| File | Content |
|---|---|
| `train_clean.csv`, `validation_clean.csv`, `test_clean.csv` | Cleaned tweets. The `clean_text` column is the input for every engine. |
| `cleaning_summary.csv`, `cleaning_examples.csv` | How many texts cleaning changed, with examples. |
| `data_quality_checks.csv` | Quality checks before and after cleaning. |
| `duplicate_analysis.csv`, `cross_split_overlap_report.csv` | Duplicate groups, label conflicts and overlap between splits. |
| `label_distribution.csv`, `text_length_statistics.csv` | Class balance and length statistics per split. |
| `eda_report.json` | All EDA figures in one file. |
| `charts/` | Five EDA charts (PNG). |

## Key findings

* **Nothing removed:** 59,899 records in, 59,899 out. Cleaning changed 10,826 training, 457 validation and 983
  test texts, mostly by decoding escape sequences and HTML entities.
* **No leakage between splits:** no cleaned text appears in more than one split.
* **Few duplicates:** 29 redundant copies in training (6 records have conflicting labels) and 1 in test. They
  are flagged, not removed.
* **Class balance differs between splits.** This matters for the final results (see Stage 4):

  | Split | Negative | Neutral | Positive |
  |---|---:|---:|---:|
  | Train | 15.5 % | 45.3 % | 39.1 % |
  | Validation | 15.6 % | 43.5 % | 41.0 % |
  | Test | 32.3 % | 48.3 % | 19.3 % |

* **Emojis appear only in the test split.** The train and validation splits are pure ASCII: emojis were removed
  from the 2013–2016 SemEval data they come from. Stage 3 explains how the emoji engine handles this.

## Next stage

[Stage 3 — Model Input Preparation](../Stage_3_Model_Input_Preparation/Stage_3_Documentation.md) reads
`results/*_clean.csv` from this folder.
