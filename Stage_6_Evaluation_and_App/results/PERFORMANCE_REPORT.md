# Sentiment Analysis Using DAAF — Technical Performance Report

*Generated automatically from `Stage_6_Evaluation_and_App/results/final_performance_report.json` on 2026-12-18.*
All values below are actual results of the executed pipeline. Test-set results were computed once, after the
models and the DAAF configuration were frozen in Stages 4 and 5.

## 1. Summary

* **Primary metric (macro F1, test):** DAAF **0.6896**, DistilBERT 0.6886; best system: **Fixed Fusion** (0.6902).
* DAAF improves on the strongest single engine (DistilBERT) by +0.0010 macro F1 on the test set; the paired-bootstrap 95% interval for the difference is [-0.0030, +0.0052], so the difference is within resampling noise.
* Emoji evidence was usable in **755** of 12284 test tweets (mean emoji weight there: 0.387). The emoji branch changed 63 DAAF predictions: 37 became correct, 20 became wrong.

## 2. Dataset

* Source: `cardiffnlp/tweet_eval` (configuration `sentiment`), Hub revision `b3a375baf0f409c77e6bc7aa35102b7b3534f8be`.
* Samples: train 45,615, validation 2,000, test 12,284 (identical to the reference counts).
* No record was removed in Stages 1–2. Duplicates are flagged, not deleted; there is no exact-text overlap between splits.
* **Finding:** the train and validation splits contain no emoji characters (they are pure ASCII); only the test split
  contains emojis. The emoji engine was therefore trained on the Emoji Sentiment Ranking annotations and its fusion
  prior could not be tuned (see `Stage_4_Sentiment_Engines/Stage_4_Documentation.md`).
* Test emoji evidence status: no_emoji: 11451, available: 755, unrecognized_only: 78.

## 3. Model training summary

* DistilBERT best epoch: 3 (validation macro F1 0.7333); training time 5.15 h on CPU.
* Emoji classifier: LogisticRegression(C=4.0).

| Epoch | Train loss | Val loss | Val accuracy | Val macro F1 |
|---|---:|---:|---:|---:|
| 1 | 0.7028 | 0.6232 | 0.7310 | 0.7043 |
| 2 | 0.5298 | 0.6196 | 0.7415 | 0.7265 |
| 3 | 0.4256 | 0.6441 | 0.7495 | 0.7333 |

## 4. Individual engines (validation)

| Engine | n | Accuracy | Macro F1 | Weighted F1 | Note |
|---|---:|---:|---:|---:|---:|
| VADER (compound thresholds) | 2000 | 0.5675 | 0.5555 | 0.5585 | raw-score baseline |
| VADER (mapped probabilities) | 2000 | 0.5965 | 0.5570 | 0.5906 | train-fitted mapper |
| DistilBERT | 2000 | 0.7495 | 0.7333 | 0.7495 | fine-tuned, best validation epoch |
| Emoji | 0 | – | – | – | 0 samples with usable emoji evidence |

## 5. Fusion strategies (validation, used for selection — optimistic for tuned systems)

| System | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| VADER only | 0.5965 | 0.5570 | 0.5906 |
| DistilBERT only | 0.7495 | 0.7333 | 0.7495 |
| Equal-weight fusion | 0.7415 | 0.7229 | 0.7415 |
| Fixed-weight fusion | 0.7530 | 0.7367 | 0.7530 |
| Dynamic fusion (confidence, plain) | 0.7425 | 0.7240 | 0.7425 |
| Dynamic fusion (confidence, tuned) | 0.7480 | 0.7319 | 0.7478 |
| DAAF (fuzzy, plain π=1 γ=1) | 0.7380 | 0.7198 | 0.7378 |
| DAAF (fuzzy, tuned) — final | 0.7480 | 0.7321 | 0.7479 |

## 6. Final test performance

| System | Evaluated on | n | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| VADER | full test set | 12284 | 0.5595 | 0.5583 | 0.5433 | 0.5333 | 0.5536 |
| DistilBERT | full test set | 12284 | 0.6904 | 0.6841 | 0.6939 | 0.6886 | 0.6905 |
| Emoji | emoji-evidence subset (n=755) | 755 | 0.5325 | 0.5145 | 0.4578 | 0.4410 | 0.4794 |
| Equal Fusion | full test set | 12284 | 0.6889 | 0.6846 | 0.6861 | 0.6837 | 0.6887 |
| Fixed Fusion | full test set | 12284 | 0.6921 | 0.6859 | 0.6952 | 0.6902 | 0.6922 |
| Dynamic Fusion | full test set | 12284 | 0.6906 | 0.6831 | 0.6939 | 0.6877 | 0.6908 |
| DAAF | full test set | 12284 | 0.6923 | 0.6858 | 0.6953 | 0.6896 | 0.6925 |

Per-class F1 (test):

| System | Negative F1 | Neutral F1 | Positive F1 |
|---|---:|---:|---:|
| VADER | 0.4781 | 0.6282 | 0.4936 |
| DistilBERT | 0.6989 | 0.6907 | 0.6761 |
| Emoji | 0.3784 | 0.2722 | 0.6725 |
| Equal Fusion | 0.6781 | 0.7035 | 0.6693 |
| Fixed Fusion | 0.6991 | 0.6932 | 0.6783 |
| Dynamic Fusion | 0.6963 | 0.6946 | 0.6722 |
| DAAF | 0.6954 | 0.6970 | 0.6765 |

## 7. Emoji contribution (test tweets with usable emoji evidence)

| System | n | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Emoji only | 755 | 0.5325 | 0.4410 |
| DistilBERT only | 755 | 0.6596 | 0.6565 |
| DAAF without emoji branch | 755 | 0.6503 | 0.6496 |
| DAAF with emoji branch | 755 | 0.6728 | 0.6650 |

| Evidence status | n | DAAF macro F1 | DistilBERT macro F1 | Mean emoji weight |
|---|---:|---:|---:|---:|
| available | 755 | 0.6650 | 0.6565 | 0.3868 |
| no_emoji | 11451 | 0.6875 | 0.6878 | 0.0000 |
| unrecognized_only | 78 | 0.7843 | 0.7677 | 0.0000 |

## 8. Reliability and weight distribution (test)

Reliability is an estimate of trustworthiness, not a probability of correctness. AUROC measures how well it
ranks the branch's correct predictions above its incorrect ones (0.5 = uninformative).

| Branch | Available | Mean reliability | Mean weight | Weight std | Branch accuracy | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| vader | 12284 | 0.4571 | 0.2998 | 0.0467 | 0.5595 | 0.6488 |
| distilbert | 12284 | 0.5943 | 0.6764 | 0.0735 | 0.6904 | 0.6853 |
| emoji | 755 | 0.4901 | 0.3868 | 0.0417 | 0.5325 | 0.7177 |

Frozen DAAF settings: fuzzy variant `with_agreement`, reliability exponent γ = 0.5, branch priors {'vader': 0.5, 'distilbert': 1.0, 'emoji': 1.0}.

## 9. Calibration (test)

| System | n | Brier | ECE | Log loss | Mean confidence |
|---|---:|---:|---:|---:|---:|
| VADER (mapped) | 12284 | 0.5791 | 0.0406 | 0.9902 | 0.6002 |
| DistilBERT | 12284 | 0.4422 | 0.1175 | 0.7491 | 0.8080 |
| Emoji (subset) | 755 | 0.5741 | 0.0530 | 0.9735 | 0.5537 |
| Equal Fusion | 12284 | 0.4376 | 0.0452 | 0.7469 | 0.6448 |
| Fixed Fusion | 12284 | 0.4317 | 0.0905 | 0.7202 | 0.7827 |
| Dynamic Fusion | 12284 | 0.4339 | 0.0946 | 0.7272 | 0.7852 |
| DAAF | 12284 | 0.4223 | 0.0141 | 0.7144 | 0.7049 |

## 10. Error analysis (test)

| Category | n | DAAF acc. | DistilBERT acc. | VADER acc. |
|---|---:|---:|---:|---:|
| sarcasm markers (#sarcasm, 'yeah right', 🙄, 'thanks a lot') | 23 | 0.6087 | 0.6522 | 0.5217 |
| negation (not, n't, never, no) | 2148 | 0.6453 | 0.6490 | 0.4665 |
| mixed sentiment (VADER pos>0 and neg>0) | 2209 | 0.6754 | 0.6754 | 0.4595 |
| ambiguous (DAAF top-2 margin < 0.1) | 1093 | 0.4712 | 0.4538 | 0.3971 |
| emoji-only text | 0 | – | – | – |
| missing emojis (no emoji) | 11451 | 0.6930 | 0.6919 | 0.5603 |
| unknown emojis only | 78 | 0.7821 | 0.7692 | 0.5641 |
| contains hashtag | 4822 | 0.6974 | 0.6898 | 0.5910 |
| branch disagreement | 5182 | 0.6125 | 0.6081 | 0.2978 |
| incorrect high-confidence (DAAF conf ≥ 0.9) | 48 | 0.0000 | 0.0000 | 0.0000 |

Examples of each category are in `Stage_6_Evaluation_and_App/results/error_examples.csv`.

## 11. Runtime and memory

* Device: cpu (CUDA available: False); CPU threads: 4.
* Model loading: 15.3 s.
* Single-input latency (end-to-end, 50 runs): mean 71.6 ms, median 72.2 ms, p95 74.9 ms.
* Batch inference on the test split: 683.4 s (55.63 ms per tweet).
* Process memory (RSS): 592 MB after loading, 1233 MB after test inference.
* GPU: not measured: no CUDA device available in this environment.

## 12. Limitations

* TweetEval train/validation contain no emojis, so the emoji engine is trained on lexicon annotations rather than
  TweetEval tweets, its fusion prior is not data-tuned, and its tweet-level quality is measured only on the
  755 test tweets with emoji evidence.
* Fusion parameters were selected on the same validation split used for DistilBERT early stopping (2,000 tweets).
* VADER and the emoji lexicon have fixed vocabularies; sarcasm, irony and domain shift remain hard for all engines.
* Confidence and reliability scores do not guarantee correctness (see the calibration and high-confidence error rows).
* The models were trained on English tweets from 2013–2017; other domains or languages may perform worse.
