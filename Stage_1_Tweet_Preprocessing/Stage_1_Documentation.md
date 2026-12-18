# Stage 1 — Tweet Text Preprocessing

Stage 1 loads the official TweetEval sentiment dataset, gives every tweet a stable ID, and applies minimal
social-media normalisation: links become `http` and user mentions become `@user`. Everything that carries
sentiment is kept unchanged: capital letters, emojis, hashtags, punctuation and elongated words such as "soooo".

## In this folder

| File | What it is |
|---|---|
| `Stage_1_Tweet_Preprocessing.ipynb` | The notebook. Run it to produce everything in `results/`. |
| `Stage_1_Documentation.md` | This document. |
| `Stage_1_Presentation.pptx` | Slides summarising the stage and its results. |
| `results/` | Files written by the notebook. |

## How to run

1. Complete the one-time setup in the project [README](../README.md#2-setup-once).
2. Open `Stage_1_Tweet_Preprocessing.ipynb` in Jupyter or VS Code and choose **Run All**.

It takes about a minute. The first run downloads the dataset (internet needed once); later runs use the cached
copy in `core/data/raw/`.

## Input

* **TweetEval, `sentiment` configuration** (`cardiffnlp/tweet_eval` on the Hugging Face Hub).
* The official splits are kept: **train 45,615**, **validation 2,000**, **test 12,284** tweets (59,899 in total).
* Labels: 0 = Negative, 1 = Neutral, 2 = Positive. This class order is used in every stage.

## What the notebook does

1. **Loads the three official splits** and assigns stable IDs such as `train_000001`. These IDs follow each tweet
   through all six stages.
2. **Validates the data:** split sizes match the reference counts, labels are valid, and IDs are unique.
3. **Applies the preprocessing rules** from `core/configs/preprocessing_config.json`:

   | Rule | Applied? |
   |---|---|
   | Links (`https://…`, `www.…`) → `http` | Yes |
   | User mentions (`@name`) → `@user` | Yes |
   | Lowercasing | No |
   | Removing emojis, hashtags or punctuation | No |
   | Stemming, lemmatisation, stop-word removal | No |

   The same function (`daaf.preprocessing.preprocess_tweet`) is used by the final app, so the model always sees
   text prepared the same way.
4. **Verifies every record:** the only differences between the original and processed text are the link and
   mention replacements. Emoji sequences, hashtags, labels, IDs and split membership are unchanged.
5. **Shows before-and-after examples** and saves the outputs.

## Results (`results/`)

| File | Content |
|---|---|
| `train_processed.csv`, `validation_processed.csv`, `test_processed.csv` | Every tweet with its ID, original text, processed text and label. |
| `preprocessing_summary.json` | The rules used and per-split counts (records changed, links and mentions found, records removed). |
| `preprocessing_examples.csv` | Before-and-after examples. |
| `dataset_manifest.json` | Dataset source, revision and split sizes, for reproducibility. |

## Key findings

* **No tweet is removed.** All 59,899 records keep their text, label and ID.
* Most mentions in TweetEval are already written as `@user`. In the training split, 394 tweets change: 307
  mentions are rewritten and 95 links are normalised.
* The training split contains **no emoji characters**. Only the test split has emojis; Stage 2 confirms and
  explains this.

## Next stage

[Stage 2 — Data Cleaning and EDA](../Stage_2_Data_Cleaning_EDA/Stage_2_Documentation.md) reads
`results/*_processed.csv` from this folder.
