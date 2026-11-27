# Module 2 model evaluation

Generated 2026-11-27 18:46 UTC by `evaluate_models.py`.

## Development set: 250 labelled articles (5-fold cross-validation)

| System | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|
| finbert_raw | 60.8% | 0.605 | 0.619 | 0.609 |
| lexicon | 44.0% | 0.623 | 0.430 | 0.388 |
| stacked_calibrator | 68.4% | 0.681 | 0.688 | 0.680 |

| System | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| finbert_raw | POSITIVE | 0.643 | 0.607 | 0.624 | 89 |
| finbert_raw | NEGATIVE | 0.659 | 0.794 | 0.721 | 73 |
| finbert_raw | NEUTRAL | 0.513 | 0.455 | 0.482 | 88 |
| lexicon | POSITIVE | 0.636 | 0.157 | 0.252 | 89 |
| lexicon | NEGATIVE | 0.857 | 0.247 | 0.383 | 73 |
| lexicon | NEUTRAL | 0.377 | 0.886 | 0.529 | 88 |
| stacked_calibrator | POSITIVE | 0.703 | 0.798 | 0.747 | 89 |
| stacked_calibrator | NEGATIVE | 0.696 | 0.753 | 0.724 | 73 |
| stacked_calibrator | NEUTRAL | 0.643 | 0.511 | 0.570 | 88 |

Calibrator accuracy over 10 different random splits: 67.1% ± 0.8%.

![FinBERT](confusion_dev_finbert_raw.png) ![Calibrator](confusion_dev_stacked_calibrator.png)
