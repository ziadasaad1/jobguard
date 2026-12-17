# Baseline: TF-IDF + Logistic Regression

Features: F1 TF-IDF (unigrams + bigrams, min_df=3, 20,000 terms, fitted on train).
Model: LogisticRegression, class_weight="balanced", liblinear, seed 42.
C chosen on validation by fraud F1 from [0.1, 0.3, 1, 3, 10, 30, 100, 300]: **C = 30**.

## Validation results (threshold 0.5)
| Metric | Value |
|---|---|
| Fraud F1 | 0.893 |
| Fraud recall | 0.837 |
| Fraud precision | 0.956 |
| PR-AUC | 0.923 |
| Accuracy (reported, not used to choose) | 0.990 |
| 5-fold CV fraud F1 on train | 0.851 ± 0.029 |
| Training time | 1.00 s |
| Prediction time | 0.0017 ms per post |

## Confusion matrix (validation, 2,640 posts)
| | Predicted real | Predicted fake |
|---|---|---|
| True real | 2,506 | 5 |
| True fake | 21 | 108 |

Caught 108 of 129 fakes; 5 real posts wrongly flagged.

## C grid (validation)
| C | fraud_f1 | fraud_precision | fraud_recall | pr_auc | accuracy |
|---|---|---|---|---|---|
| 0.1 | 0.686 | 0.577 | 0.845 | 0.865 | 0.962 |
| 0.3 | 0.774 | 0.693 | 0.876 | 0.89 | 0.975 |
| 1 | 0.821 | 0.791 | 0.853 | 0.909 | 0.982 |
| 3 | 0.845 | 0.845 | 0.845 | 0.918 | 0.985 |
| 10 | 0.871 | 0.908 | 0.837 | 0.921 | 0.988 |
| 30 | 0.893 | 0.956 | 0.837 | 0.923 | 0.99 |
| 100 | 0.886 | 0.972 | 0.814 | 0.923 | 0.99 |
| 300 | 0.886 | 0.972 | 0.814 | 0.924 | 0.99 |

## Strongest terms
- Push towards FAKE: link urltok, use link, apply use, accion, receptionist, ux, subsea, hospital, offshore, earn, novation, migration, phonetok, clerk, link
- Push towards REAL: english, software, recruitment, startup, web, commission, client, exceptional, comfortable, digital, expect, fast, new, like, officer

Test set and EMSCAD-LLM were not used here (final evaluation only).
