# User Guide — Sentiment Analysis Using DAAF

## Starting the application
From the project folder, with the virtual environment active, run:
```bash
streamlit run app.py
```
Your browser opens the page. The first analysis after start-up takes a few seconds while the engines load;
after that, each analysis typically takes well under a second on a laptop CPU.

## Analysing text
1. Type or paste text into **Text to analyse**. You can use normal sentences, tweets, hashtags (`#happy`),
   mentions (`@someone`), links, emojis and several sentences. The maximum length is 1,000 characters (configurable).
2. Press **Analyse Sentiment**.
3. **Clear** empties the box and removes the result.
4. The **example buttons** fill in a sample text and analyse it immediately with the real models.

Empty or too-long input produces a message instead of a result.

## Reading the result
### Final sentiment
The large coloured label is the DAAF decision: **Negative** (red), **Neutral** (grey) or **Positive** (blue).
The bar chart shows the fused probability of each class, and the label is the class with the highest bar.
The badge *Emoji evidence: used / none* tells you whether emojis contributed.

### Individual engine cards
* **VADER** shows its raw lexicon scores. *Positive*, *negative* and *neutral* are the proportions of the text in
  each category, and *compound* is the overall polarity from −1 to +1. These raw scores are **not**
  probabilities. The chart under the card shows probabilities obtained by a calibration model trained on
  labelled tweets.
* **DistilBERT** shows the transformer's class probabilities, its confidence (highest probability) and its
  entropy (how spread out the probabilities are; lower means more decisive).
* **Emoji** lists the detected emojis, how many the emoji lexicon recognises, and how many are positive,
  negative or neutral. If the text has no recognised emoji, the card says:
  *"No usable emoji evidence detected. The emoji branch was excluded from DAAF fusion for this input."*
  In that case no emoji probabilities are shown, because none are invented.

Each card also shows that engine's **reliability** (0–1) and **dynamic weight** (its share of the final result).

### DAAF fusion section
* The table and bar chart show each engine's reliability and weight. The weights of the available engines always
  add up to 100 %, and an unavailable engine has 0 %.
* *Engine probabilities vs. fused result* compares each engine's probabilities with the fused distribution.
  Hover over any bar to see exact values.

### Technical details (expandable)
For readers interested in the mechanics:
* The preprocessed text.
* The aggregation formula and the frozen settings.
* For each available engine, the fuzzy inputs, the firing strength of every rule and the defuzzified reliability.
* The time spent in each step.

## Tips and limitations
* Sarcasm ("Great, another delay…"), irony and mixed opinions are hard for every engine. Treat the result as an
  estimate, not a fact.
* Very new emojis may not be in the 2015 emoji lexicon. They are shown as *unknown* and ignored.
* Confidence and reliability describe how sure the system is. They do not guarantee correctness.

## Privacy
Your text is processed in memory only. The application does not store, log or transmit it, and it does not show
internal file paths.
