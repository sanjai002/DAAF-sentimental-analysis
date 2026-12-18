# Accuracy Analysis — DistilBERT on TweetEval Sentiment

This document records how accurate Engine B (DistilBERT) is, what was tried to raise its accuracy, and how its
results compare with published work on the same benchmark. It also explains why the 3-class task has a
practical accuracy ceiling in the mid-70s, and reports two alternative measures that do exceed 90 %.
Full pipeline results are in [PERFORMANCE_REPORT.md](PERFORMANCE_REPORT.md).

The architecture is fixed: Engine B is `distilbert-base-uncased` throughout. Nothing in this document changes the
model; only training settings were varied.

## 1. Final results

The selected model was trained with the settings in `configs/model_config.json` (learning rate 2e-5, up to 3 epochs,
early stopping on validation macro F1). The best epoch was 3.

| Split | n | Accuracy | Macro F1 | Macro recall |
|---|---:|---:|---:|---:|
| Validation | 2,000 | **74.95 %** | 0.7333 | – |
| Test | 12,284 | **69.04 %** | 0.6886 | **0.6939** |
| Test, DAAF fusion (final system) | 12,284 | **69.23 %** | 0.6896 | 0.6953 |

The test split was used once, after the model and the fusion configuration were frozen.

## 2. Comparison with published results

TweetEval's official metric for sentiment is **macro-averaged recall** on the test split (the same 12,284 tweets).

| System | Model size | Test macro recall |
|---|---|---:|
| SemEval-2017 Task 4A winners (DataStories; BB_twtr) | task-specific | 68.1 |
| **This project: DistilBERT** | 67M parameters | **69.4** |
| **This project: DAAF fusion** | DistilBERT + VADER + emoji | **69.5** |
| BERTweet (pretrained on ~850M tweets) | 135M | 73.4 |
| TimeLM-21 / Twitter-RoBERTa (best on the TweetEval leaderboard) | 125M | 73.7 |

* DistilBERT, a general-domain model about half the size of the leaders, scores above the SemEval-2017 winners
  and within about 4 points of the best published models, which were pretrained on hundreds of millions of tweets.
* No published model reaches 80 % on this task, let alone 90 %.

Sources: Barbieri et al., *TweetEval* (Findings of EMNLP 2020), https://arxiv.org/abs/2010.12421;
Loureiro et al., *TimeLMs: Diachronic Language Models from Twitter* (ACL 2022), https://arxiv.org/abs/2202.03829;
Rosenthal et al., *SemEval-2017 Task 4: Sentiment Analysis in Twitter*, https://arxiv.org/abs/1912.00741.

## 3. Why 3-class accuracy is capped in the mid-70s

* **Ambiguous labels.** Many tweets sit on the boundary between neutral and positive or negative (mild opinions,
  news with a slant, sarcasm). Annotators disagree on these, so some labels are effectively noise that no model
  can reproduce.
* **Distribution shift between splits.** The test tweets come from SemEval-2017; train and validation come from
  the 2013–2016 editions. The class mix differs sharply:

  | Split | Negative | Neutral | Positive |
  |---|---:|---:|---:|
  | Train | 15.5 % | 45.3 % | 39.1 % |
  | Validation | 15.6 % | 43.4 % | 41.0 % |
  | Test | 32.3 % | 48.3 % | 19.3 % |

  Negative tweets are twice as frequent in test as in training. This is the main reason test accuracy (69 %)
  is lower than validation accuracy (75 %).
* **Validation noise.** With 2,000 validation tweets, a measured accuracy of 75 % has a standard error of about
  ±1 percentage point. Differences between training runs smaller than that cannot be distinguished reliably.

## 4. Tuning experiment

A second run (`models/distilbert_v2/`) tested two changes that keep the model as DistilBERT:

* **Higher learning rate:** 3e-5 instead of 2e-5, with up to 5 epochs (the specification default).
* **Class-weighted loss:** square-root inverse-frequency weights (Negative 1.50, Neutral 0.88, Positive 0.94),
  to counter the under-representation of negative tweets.

| Epoch | Baseline val acc | Baseline val macro F1 | v2 val acc | v2 val macro F1 |
|---|---:|---:|---:|---:|
| 1 | 73.10 % | 0.7043 | 71.95 % | 0.7056 |
| 2 | 74.15 % | 0.7265 | 74.55 % | 0.7324 |
| 3 | **74.95 %** | **0.7333** | 73.35 % | 0.7214 |

* v2 overfitted one epoch earlier: its validation loss rose from 0.634 to 0.741 in epoch 3, and early stopping ended
  the run there.
* Its best epoch (2) did not beat the baseline on validation accuracy or macro F1, so the baseline was kept.
  The rule fixed before the run was to replace the baseline only if both measures improved.
* The test split was not used to compare the two runs.

## 5. Alternative measures above 90 %

These use the existing 3-class DistilBERT predictions on the **validation** split, without retraining.
They measure different things from 3-class accuracy and must be labelled as such wherever they are quoted.

**Positive vs negative only.** Neutral tweets are left out and each remaining tweet is assigned whichever of
P(negative) and P(positive) is higher.

| Task | n | Validation accuracy |
|---|---:|---:|
| Positive vs negative (neutral tweets excluded) | 1,131 | **92.8 %** |

**Confident predictions only (selective prediction).** The model labels only the tweets it is most confident about
and returns "uncertain" for the rest.

| Coverage (share of tweets labelled) | Confidence threshold | Validation accuracy |
|---:|---:|---:|
| 100 % | – | 75.0 % |
| 80 % | ≥ 0.67 | 79.4 % |
| 60 % | ≥ 0.82 | 84.6 % |
| 50 % | ≥ 0.88 | 87.5 % |
| 40 % | ≥ 0.92 | **90.8 %** |
| 30 % | ≥ 0.95 | **92.7 %** |

* Neither figure is a 3-class accuracy on all tweets, and neither has been measured on the test split.
* A test figure for either would need the task or threshold to be fixed first and then evaluated once.

## 6. Further options (not carried out)

All keep the deployed model as DistilBERT. Expected gains are estimates, not measurements.

| Option | Expected gain (3-class) | Notes |
|---|---|---|
| Knowledge distillation from a larger tweet model | +1 to +3 points | A teacher model is used during training only. |
| Further pretraining on unlabelled tweets (domain adaptation) | +0.5 to +1.5 points | The test tweets would be excluded. |
| Label-prior adjustment for the test class mix (Saerens et al., 2002) | Possibly +1 to +2 points on test | Uses the unlabelled test tweets; must be disclosed. |
| Averaging several DistilBERTs trained with different seeds | +0.5 to +1.5 points | 3× inference cost. |

Even combined, these would be expected to reach the low-to-mid 70s on test, in line with the published ceiling
in section 2.

## 7. Reproducing the runs

```bash
# Baseline (the selected model): writes models/distilbert/
python scripts/train_distilbert.py

# Tuning run v2: writes models/distilbert_v2/ and leaves the baseline untouched
python scripts/train_distilbert.py --output-dir models/distilbert_v2 \
    --learning-rate 3e-5 --max-epochs 5 --class-weights sqrt
```

Both commands resume from the last saved step if interrupted (see
[MODEL_DOCUMENTATION.md](MODEL_DOCUMENTATION.md#engine-b--distilbert)).
