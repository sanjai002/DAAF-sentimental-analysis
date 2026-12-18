# Project Overview — Sentiment Analysis Using DAAF

## What the application does
A user types or pastes text: a sentence, a product review or a social-media post with hashtags, mentions and
emojis. The application returns one of **Negative, Neutral or Positive**. It also shows how each of three
independent analysers judged the text, how trustworthy each one was for this input, and how much each one
contributed to the final answer.

## Why three engines
Each technique has different strengths:

| Engine | Strength | Typical weakness |
|---|---|---|
| VADER (lexicon and rules) | Transparent; handles capitals, `!!!`, intensifiers and emoticons | Fixed vocabulary; weak on context, sarcasm and domain words |
| DistilBERT (transformer) | Context, negation, word order; learns from 45k labelled tweets | Opaque; can be over-confident; costs more compute |
| Emoji model | Uses emojis, which often carry the sentiment of short posts | Only available when recognised emojis are present |

A single fixed combination would trust an engine equally on texts where it is strong and where it is weak.
DAAF estimates, **for each input**, how reliable every engine is, and weights the engines accordingly.

## How the components work together
1. **Preprocessing** (Stages 1–2):
   * URLs become `http` and mentions become `@user`.
   * HTML entities and literal escapes are decoded, and invisible and control characters are removed.
   * Emojis (including ZWJ sequences and skin tones), hashtags, capitalisation and punctuation are kept.
2. **Engines** (Stages 3–4): each engine produces a probability vector in the fixed order
   [Negative, Neutral, Positive]. The emoji engine declares itself *unavailable* when no recognised emoji is present.
3. **Reliability** (Stage 5): branch-specific indicators go into a Mamdani fuzzy system per engine, which
   outputs a reliability score in [0, 1]. Examples of indicators:
   * DistilBERT: confidence, entropy, margin.
   * VADER: compound strength, consistency.
   * Emoji: evidence count, coverage, polarity consistency.
4. **Fusion** (Stage 5): reliabilities are normalised into weights over the available engines, and the engines'
   probability vectors are averaged with these weights. The highest fused probability is the result.
5. **Evaluation and integration** (Stage 6): the frozen system is evaluated once on the official test split. The
   Streamlit app calls the same inference class.

## Development stages
| Stage | Topic | Notebook |
|---|---|---|
| 1 | Tweet text preprocessing | `notebooks/DAAF_Stage_1_Tweet_Preprocessing.ipynb` |
| 2 | Data cleaning and EDA | `notebooks/DAAF_Stage_2_Data_Cleaning_EDA.ipynb` |
| 3 | Model input preparation and feature engineering | `notebooks/DAAF_Stage_3_Model_Input_Preparation.ipynb` |
| 4 | Independent sentiment engines | `notebooks/DAAF_Stage_4_Individual_Branches.ipynb` |
| 5 | Fuzzy reliability and adaptive fusion | `notebooks/DAAF_Stage_5_DAAF_Fusion.ipynb` |
| 6 | Final evaluation, integration and frontend | `notebooks/DAAF_Stage_6_Evaluation_Integration.ipynb` |

Each stage has a presentation in `presentations/DAAF_Stage_N.pptx`.

## Key design decisions
* **One implementation.** The notebooks, tests and frontend import the same `daaf` package, so there is no
  duplicated ML logic.
* **No silent data changes.** All 59,899 records keep their stable IDs. Duplicates are flagged rather than removed.
* **No fabricated output.** A missing emoji signal means *unavailable* (weight 0), not "neutral". Missing
  models raise clear errors rather than producing placeholder output.
* **Test data is used once.** Every model, mapping, fuzzy setting and fusion parameter is fixed before Stage 6.
* **Honest reporting.** Results in `docs/PERFORMANCE_REPORT.md` are generated from the executed outputs,
  including cases where fusion does not beat the best single engine.
