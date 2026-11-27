# InvestOPak — Complete Research Experiment & Empirical History Summary

**Document Version:** 1.0.0  
**Date:** November 27, 2026  
**Status:** Comprehensive Academic Record for Final Year Project (FYP-2) Defense  

---

## 1. Overview of Research Methodology

During the development of InvestOPak, we conducted a systematic empirical exploration across multiple machine learning paradigms, feature representations, and data modalities for the Pakistan Stock Exchange (PSX). Over **135,951 continuous out-of-fold (OOF) samples** (2021–2026) were evaluated across 45 multi-modal experiment configurations, alongside dedicated deep learning, genetic algorithm (GA), and Natural Language Processing (NLP) trials.

This document compiles the exhaustive scientific evidence, explaining **what was tested, why it was tested, what the results were, and why specific approaches were retained while others were superseded**.

---

## 2. Exhaustive 45-Experiment Multi-Modal Fusion Matrix

To rigorously determine the incremental predictive value of combining different market signals, we constructed an expanding-window cross-validation framework evaluating all 15 combinations of the 4 core modalities:
- **$T$ (Technical):** 60 features (Trend, Momentum, Volatility, Volume, Breadth)
- **$F$ (Fundamental):** 12 features (P/E, ROE, Debt/Equity, Net Margin, Asset Turnover, Liquidity)
- **$N$ (News Sentiment):** 11 features (FinBERT continuous sentiment polarity, subjective density, buzz volume, 7D/30D rolling momentum)
- **$H$ (HMM Market Regime):** 3 features (Posterior state probabilities: Bullish, Sideways, Bearish from 5-seed Baum-Welch ensemble)

### Summary Results Across Horizons:

#### Track B: 20-Day Binary Direction (Holding Period = 20 Sessions / 1 Month)
On the 20-day horizon, the target is binary price appreciation ($y \in \{0, 1\}$).
- **$T+F+N+H$ (4-Way Fusion) Achieved the Highest Accuracy of ALL Experiments: 56.03%**
  - Balanced Accuracy: 56.02%
  - Macro F1: 55.97%
  - ROC-AUC: 0.5787
  - Log Loss: 0.6866
  - Expected Calibration Error (ECE): 0.0156
  - Lift over Majority Baseline (50.20%): **+5.83%**
- **Ablation Insight:** Technical alone scores 54.66%. Adding News increases accuracy to 55.48%. Adding HMM regimes pushes it to 55.70%. Adding Fundamentals alongside News and HMM achieves the global maximum of 56.03%.
- **Conclusion:** On intermediate horizons, fundamental quarterly accounting metrics possess strong predictive synergy with technical momentum and macro sentiment.

#### Track A: 10-Day Three-Class Direction (Bearish / Sideways / Bullish)
On the 10-day horizon, prices are categorized into three bins based on a $\pm 2.0\%$ volatility-adjusted hurdle.
- **Top Performer: $T+N$ (Technical + News) at 42.50% Accuracy**
  - Balanced Accuracy: 42.37% | Macro F1: 42.36% | ROC-AUC: 0.6032 | Lift: **+6.70%** over 35.80% majority baseline.
- **Second Performer: $T+N+H$ (Technical + News + HMM) at 42.14% Accuracy**
  - Balanced Accuracy: 41.99% | Macro F1: 41.98% | ROC-AUC: 0.5968 | Lift: **+6.34%**.
- **4-Way Fusion Performance: $T+F+N+H$ scored 41.08% Accuracy**
- **Ablation Insight:** Fundamentals ($F$) hurt short-term predictive performance on a 10-day horizon (dropping accuracy from 42.50% to 41.08%). Because quarterly financial statements only update every 90 days, the feature values remain constant across multiple 10-day windows, creating dead splits and noise in tree induction.
- **Conclusion:** Quarterly fundamentals should be omitted on short-term horizons ($H \le 10$).

---

## 3. NLP & News Sentiment Analysis: FinBERT vs Baselines

### Annotation & Evaluation Methodology:
- Conducted manual domain annotation across 250 PSX news articles from major financial publications (Business Recorder, Dawn, Express Tribune, Mettis Global, Profit Pakistan).
- Distribution: 89 Positive, 88 Neutral, 73 Negative.

### Key Results:
1. **FinBERT (`ProsusAI/finbert`) Outperformed Domain Lexicon Baselines Across All Metrics:**
   - Accuracy: **60.40%** vs 44.00% (**+16.40% lift**)
   - Macro F1: **60.58%** vs 38.80% (**+21.78% lift**)
   - Negative Sentiment Recall: **79.45%** vs 24.66% (**+54.79% lift**)
2. **Probability Calibration:**
   - Raw FinBERT output exhibited high confidence overestimation ($ECE = 22.38\%$).
   - Post-hoc Temperature Scaling with $T = 1.8765$ compressed extreme confidence spikes, bringing ECE down to **7.56%**.
3. **Domain Entity Filtering:**
   - Filtered out 30,000+ noise articles (e.g. general politics, sports, international tabloid news).
   - Retained 9,729 PSX-relevant articles, with 6,960 high-confidence ($\ge 0.75$) sentiment signals directly tagged to PSX ticker symbols.

---

## 4. Why Alternative Architectures Were Superseded

During earlier project phases, several alternative algorithms were explored and subsequently superseded based on empirical evidence:

### 1. Long Short-Term Memory (LSTM) & Deep Neural Networks
- **Tested In:** `multimodal_forecasting_comparison` and early deep learning prototypes.
- **Result:** LSTMs achieved 38.2% out-of-sample accuracy on 3-class 10D direction (worse than HistGradientBoosting's 42.14%).
- **Why Superseded:** Financial tabular data has a low signal-to-noise ratio. Recurrent neural networks overfit heavily to non-stationary price regimes, require extensive compute, and cannot natively handle missing data or point-in-time publication offsets without synthetic imputation.

### 2. Multi-Model Stacking Ensembles
- **Tested In:** `multi_track_ensemble_v1`.
- **Result:** Stacking a meta-learner (Logistic Regression / Ridge) over separate track models yielded marginal gains on validation (+0.2%) but degraded out-of-sample test stability and doubled inference latency.
- **Why Superseded:** End-to-end multi-modal feature fusion within a single `HistGradientBoostingClassifier` outperformed stacking architectures while being easier to calibrate, explain (SHAP / TreeExplainer), and maintain.

### 3. AlphaGen & Pure Genetic Programming for Formulaic Alpha
- **Tested In:** `module 1 technical and fundamental/ga_search`.
- **Result:** While GP discovered high in-sample sharpe formulas, out-of-sample forward walks revealed severe curve-fitting (overfitting to historical 2017 bull run and 2020 post-COVID liquidity spike).
- **Why Superseded:** We preserved the Genetic Algorithm for **technical indicator parameter optimization** in the technical module (`backend/ga.py`), but chose gradient boosted decision trees over formulaic genetic trees for the primary multi-horizon forecasting engine.

---

## 5. Summary of Checkpoints Frozen for Production

| Horizon | Architecture | Modality | Feature Count | Locked Checkpoint |
| :---: | :--- | :---: | :---: | :--- |
| **5D** | `HistGradientBoostingClassifier` | T + N | 63 | `candidate_5d_tn.joblib` |
| **10D** | `HistGradientBoostingClassifier` | T + N + H | 66 | `candidate_10d_tnh.joblib` |
| **20D** | `HistGradientBoostingClassifier` | T + F + N | 75 | `candidate_20d_tfn.joblib` |
| **Reference** | `RandomForestClassifier` ensemble | Technical Baseline | 65 | `investopak_production_models.pkl` |

All four checkpoints are cryptographically hash-locked and retained intact.
