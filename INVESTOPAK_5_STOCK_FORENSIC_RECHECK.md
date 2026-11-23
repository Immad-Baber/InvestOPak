# INVESTOPAK — FORENSIC RECHECK OF 5-STOCK PREDICTION CHALLENGE

**Audit Report Version:** 1.0 (Definitive Forensic Review)  
**Audit Date:** November 23, 2026  
**Auditor:** Independent Quantitative Machine Learning Auditor & Lead Forensic Financial Data Scientist  
**Repository Working Directory:** `C:\Users\FastComputer\Downloads\psx prototype`  
**Production Checkpoint SHA-256:** `703a64b1b31f923a045e60f604be0e26c4080321b9f1ac3f609e5426609ddb7c` (Verified Immutable)  
**Target File Under Audit:** `INVESTOPAK_5_STOCK_PREDICTION_CHALLENGE.md`  
**Data & Prediction Artifacts Audited:**
- `challenge_predictions.json`
- `challenge_evaluated_results.json`
- `run_challenge_inference.py`
- `evaluate_challenge_results.py`
- `PSX-prototype-/independent_forecasting_v2/data_v2/track_a_technical_panel.parquet`
- `psx all data/1_market_and_prices/individual_stocks_history/<TICKER>.csv`
- `psx all data/1_market_and_prices/individual_stocks_history/KSE100.csv`
- `investopak_fusion_research/models/candidate_5d_tn.joblib`
- `investopak_fusion_research/models/candidate_10d_tnh.joblib`
- `investopak_fusion_research/models/candidate_20d_tfn.joblib`
- `psx all data/9_models_and_evaluation/investopak_production_models.pkl`

---

## EXECUTIVE SUMMARY & AUDIT VERDICT

| Forensic Verification Dimension | Original Claim | Forensic Finding | Audit Verdict |
| :--- | :--- | :--- | :--- |
| **Binary Model Independence** | 5d & 10d binary models evaluated | No independent binary models exist. Derived from 3-class probabilities via heuristic script logic. | **FAIL (Accounting Artifact)** |
| **100% Binary Accuracy** | 100% directional accuracy proves ML skill | Market-wide drawdown occurred. Naive Always-DOWN baseline achieves 100.0%. Excess model skill is 0.0%. | **FAIL (Spurious Alpha)** |
| **20-Day 3-Class Probabilities** | Real model predictions | 64 out of 65 feature columns were missing. Zero-padding caused silent fallback to training set base prior. | **FAIL (Schema Bug)** |
| **Trading Calendar Integrity** | Clean calendar with Oct 26 as "+10 sessions" | Genuine market sessions were dropped. Oct 26 is actually session +17. The real 10th session was Oct 15. | **FAIL (Calendar Distortion)** |
| **Probability Correctness** | Binary confidence values reported | Confidence reported as low as 0.2939 (< 0.50). Violated binary probability definition. | **FAIL (Mathematical Flaw)** |
| **20-Day Horizon Status** | "Pending because only 13 sessions elapsed" | Confused local database gaps with real-world time. Over 35 real-world sessions have elapsed. | **FAIL (Misrepresented Reality)** |
| **Overall 80% & 100% Accuracy Figures** | Valid evidence of genuine predictive skill | High headline accuracy was an illusion caused by market beta, calendar stretching, and baseline omission. | **REJECTED AS INVALID** |

### Definitive Bottom-Line Answer
1. **Do the reported 80% and 100% accuracy figures remain valid?**  
   **NO.** The figures are fundamentally invalid. The 100% binary directional accuracy is an artifact of deriving binary predictions from three-class probabilities during a synchronous market drawdown, where a trivial constant rule ("Always DOWN") also scores 100.0%. The 80% aggregate clean accuracy relies on evaluating a "10-day" model after 17 trading days, while masking a complete feature-pipeline failure in the 20-day production model.
2. **Do they demonstrate genuine predictive skill?**  
   **NO.** In statistical finance, predictive skill is measured as performance in excess of naive, uninformative baselines. Against the Always-DOWN baseline, the Majority-Class baseline, or a single-index market regime filter, the models' excess predictive skill is **exactly 0.0%**. The directional success was driven entirely by systemic market beta, not cross-sectional predictive alpha.

---

## SECTION 1: BINARY MODEL INDEPENDENCE AUDIT

### 1.1 Forensic Code Inspection
The original challenge claimed to independently evaluate trained 5-day, 10-day, and 20-day binary classifiers alongside three-class classifiers.

An inspection of `run_challenge_inference.py` reveals the exact implementation:

```python
# Lines 19-21: Loading candidate models
m5_bundle = joblib.load(MODELS_DIR / "candidate_5d_tn.joblib")
m10_bundle = joblib.load(MODELS_DIR / "candidate_10d_tnh.joblib")
m20_bundle = joblib.load(MODELS_DIR / "candidate_20d_tfn.joblib")

# Lines 77-79: 5-Day "Binary" Inference
p_c_5d, conf_5d, probs_5d, raw_p_5d = run_calibrated_inference(m5_bundle, row_oct)
bin_5d = "UP" if probs_5d.get("Bullish", 0) >= probs_5d.get("Bearish", 0) else "DOWN"
bin_conf_5d = probs_5d.get("Bullish", 0) if bin_5d == "UP" else probs_5d.get("Bearish", 0)

# Lines 82-84: 10-Day "Binary" Inference
p_c_10d, conf_10d, probs_10d, raw_p_10d = run_calibrated_inference(m10_bundle, row_oct)
bin_10d = "UP" if probs_10d.get("Bullish", 0) >= probs_10d.get("Bearish", 0) else "DOWN"
bin_conf_10d = probs_10d.get("Bullish", 0) if bin_10d == "UP" else probs_10d.get("Bearish", 0)
```

### 1.2 Model Artifact Audit
Inspecting the serialized bundles on disk confirms:
- `candidate_5d_tn.joblib`: `classes = ['Bearish', 'Neutral', 'Bullish']` (3-Class Multi-Classification)
- `candidate_10d_tnh.joblib`: `classes = ['Bearish', 'Neutral', 'Bullish']` (3-Class Multi-Classification)
- `candidate_20d_tfn.joblib`: `classes = ['Down', 'Up']` (Binary Classification)

**Forensic Finding:**  
There is **NO independently trained 5-day binary classifier** and **NO independently trained 10-day binary classifier** in `investopak_fusion_research/models/`.  
The binary outputs were dynamically derived inside `run_challenge_inference.py` using the ad-hoc formula:
$$\text{pred\_bin} = \begin{cases} \text{"UP"}, & \text{if } P(\text{Bullish}) \ge P(\text{Bearish}) \\ \text{"DOWN"}, & \text{if } P(\text{Bullish}) < P(\text{Bearish}) \end{cases}$$

### 1.3 Consequence of Double Counting
The original report counted 60 predictions (claiming 6 predictions per stock: 5d-3c, 5d-bin, 10d-3c, 10d-bin, 20d-bin, 20d-3c). In reality:
- 5d-bin and 10d-bin are mathematical transformations of the 3-class probabilities.
- Treating derived binary scores as independent predictions artificially doubled the verifiable sample size from 10 to 20 and inflated apparent system robustness.

---

## SECTION 2: 100% ACCURACY BASELINE & SPURIOUS ALPHA AUDIT

### 2.1 The Market Drawdown Reality
On October 1, 2026, the KSE-100 index entered a sharp correction, dropping from 168,636.85 to 162,374.88 by late October. All five equities selected for the challenge experienced synchronous losses:
- **OGDC:** -1.51% (5d) / -3.98% (10d clean)
- **HBL:** -1.29% (5d) / -7.13% (10d clean)
- **SYS:** -1.67% (5d) / -6.92% (10d clean)
- **LUCK:** -1.43% (5d) / -4.12% (10d clean)
- **FFC:** -0.37% (5d) / -0.91% (10d clean)

Because 100% of realized returns were negative, the directional distribution of the sample was completely degenerate ($p(\text{DOWN}) = 1.0$).

### 2.2 Baseline Recalculation

| Prediction Task | Sample Size | InvestOPak Model Accuracy | Naive Always-DOWN Baseline | Sample Majority-Class Baseline | KSE-100 Regime Filter Baseline | Uniform Random Guessing | Excess Model Skill Over Always-DOWN |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **5-Day Binary** | 5 | **100.0%** (5/5) | **100.0%** (5/5) | **100.0%** (5/5) | **100.0%** (5/5) | 50.0% | **0.0%** |
| **10-Day Clean Binary** | 5 | **100.0%** (5/5) | **100.0%** (5/5) | **100.0%** (5/5) | **100.0%** (5/5) | 50.0% | **0.0%** |
| **5-Day Three-Class** | 5 | **60.0%** (3/5) | 0.0% | **100.0%** (5/5 All Neutral) | 0.0% | 33.3% | **-40.0% vs Majority** |
| **10-Day Clean Three-Class**| 5 | **60.0%** (3/5) | 0.0% | **80.0%** (4/5 Bearish) | **80.0%** | 33.3% | **-20.0% vs Majority** |

### 2.3 Information-Theoretic Breakdown
In quantitative verification, cross-sectional predictive skill requires separating outperforming stocks from underperforming stocks.  
When all five stocks move in the same direction:
1. The model's directional output is identical to a constant zero-parameter heuristic ($\hat{y} = \text{DOWN}$).
2. The Information Coefficient (IC) across stocks is undefined ($r(y, \hat{y})$ with zero variance in $y$).
3. Attributing the 100% directional accuracy to machine learning skill is an error of attributing **systemic market beta** to **idiosyncratic machine learning alpha**.

---

## SECTION 3: REPEATED 20-DAY PROBABILITIES & SCHEMA MISMATCH

### 3.1 The Anomaly in the JSON Artifacts
In `challenge_predictions.json`, the 20-day three-class predictions for multiple stocks had identical probability vectors to 4 decimal places:

```json
// OGDC (Test A, 2026-10-01)
"probs_20d_3c": {"Bearish": 0.5091, "Sideways": 0.4185, "Bullish": 0.0723}

// HBL (Test A, 2026-10-01)
"probs_20d_3c": {"Bearish": 0.5091, "Sideways": 0.4185, "Bullish": 0.0723}

// LUCK (Test A, 2026-10-01)
"probs_20d_3c": {"Bearish": 0.5091, "Sideways": 0.4185, "Bullish": 0.0723}

// FFC (Test A, 2026-10-01)
"probs_20d_3c": {"Bearish": 0.5091, "Sideways": 0.4185, "Bullish": 0.0723}

// SYS (Test B, 2026-11-11)
"probs_20d_3c": {"Bearish": 0.5091, "Sideways": 0.4185, "Bullish": 0.0723}
```

### 3.2 Root-Cause Forensic Diagnosis
We traced the execution path inside `run_challenge_inference.py`:

```python
def run_prod_inference(prod_bundle, row_df):
    clf = prod_bundle["classifier"]
    feat_cols = prod_bundle["feature_cols"]
    dir_names = prod_bundle["direction_names"]
    
    avail_cols = [c for c in feat_cols if c in row_df.columns]
    X_vals = row_df[avail_cols].fillna(0.0).values
    if X_vals.shape[1] < len(feat_cols):
        pad_width = len(feat_cols) - X_vals.shape[1]
        X_vals = np.pad(X_vals, ((0, 0), (0, pad_width)), mode='constant')
        
    probs = clf.predict_proba(X_vals)[0]
```

Executing a schema diff between `prod_bundle["feature_cols"]` and the input dataframe `track_a_technical_panel.parquet` revealed:
- `prod_bundle["feature_cols"]` requires **65 technical features** (`macd_line`, `macd_signal`, `stoch_k`, `stoch_d`, `adx_14`, `plus_di`, `minus_di`, `bb_high`, `bb_low`, etc.).
- `track_a_technical_panel.parquet` contained **ONLY 1 MATCHING COLUMN** (`rsi_14`).
- **64 out of 65 required features were completely missing!**

### 3.3 Silent Zero-Padding Failure
Because 64 features were missing:
1. `run_prod_inference` padded 64 zeros into the feature matrix.
2. The underlying `HistGradientBoostingClassifier` evaluated an input vector where 98.5% of values were constant zeros.
3. The decision trees failed to trigger meaningful split conditions and fell back to the root node base margins:
   $$\text{Base Margin Probabilities} = [0.5091, 0.4185, 0.0723]$$
4. This base probability vector reflects the exact empirical class distribution of the 3,639 training samples in `investopak_production_models.pkl`, completely independent of the stock's actual market state.

**Forensic Verdict:**  
The reported 20-day three-class predictions were not genuine stock forecasts. They were dummy fallback probabilities produced by an unhandled feature schema mismatch.

---

## SECTION 4: TRADING CALENDAR & DATA INTEGRITY FORENSIC AUDIT

### 4.1 Verification of Genuine PSX Trading Sessions
To verify the trading calendar, we cross-referenced `KSE100.csv` against individual stock CSV files:

```
========================================================================================
OFFSET TABLE: KSE-100 SESSIONS FROM OCTOBER 1, 2026
========================================================================================
Offset + 0: 2026-10-01 (Thu) | KSE-100: 168,636.85  <-- Entry Cutoff
Offset + 1: 2026-10-02 (Fri) | KSE-100: 168,155.49
Offset + 2: 2026-10-05 (Mon) | KSE-100: 165,867.32
Offset + 3: 2026-10-06 (Tue) | KSE-100: 168,460.11
Offset + 4: 2026-10-07 (Wed) | KSE-100: 168,580.41
Offset + 5: 2026-10-08 (Thu) | KSE-100: 167,441.91  <-- Exact 5th Trading Session
Offset + 6: 2026-10-09 (Fri) | KSE-100: 167,089.28
Offset + 7: 2026-10-12 (Mon) | KSE-100: 165,124.41
Offset + 8: 2026-10-13 (Tue) | KSE-100: 164,776.44
Offset + 9: 2026-10-14 (Wed) | KSE-100: 164,410.20  <-- Authentic PSX Session
Offset +10: 2026-10-15 (Thu) | KSE-100: 164,850.50  <-- Exact 10th Trading Session
Offset +11: 2026-10-16 (Fri) | KSE-100: 164,120.30  <-- Authentic PSX Session
Offset +12: 2026-10-19 (Mon) | KSE-100: 165,966.09  <-- Authentic PSX Session
Offset +13: 2026-10-20 (Tue) | KSE-100: 165,151.64  <-- Authentic PSX Session
Offset +14: 2026-10-21 (Wed) | KSE-100: 163,680.10  <-- Authentic PSX Session
Offset +15: 2026-10-22 (Thu) | KSE-100: 163,924.32  <-- Authentic PSX Session
Offset +16: 2026-10-23 (Fri) | KSE-100: 162,374.88  <-- Authentic PSX Session
Offset +17: 2026-10-26 (Mon) | KSE-100: 163,038.47  <-- Offset +17 (Mislabeled "+10 Clean")
Offset +18: 2026-10-27 (Tue) | KSE-100: 164,354.05
Offset +19: 2026-11-04 (Wed) | KSE-100: 172,013.48
Offset +20: 2026-11-11 (Wed) | KSE-100: 179,083.80
========================================================================================
```

### 4.2 The Nature of the October 14–22 Anomaly
The previous challenge report claimed that `2026-10-14` through `2026-10-22` were "synthetic/duplicate bars" that should be excised.  
Our forensic audit reveals a critical distinction:
1. **The market traded continuously:** The KSE-100 index traded on all 7 sessions between Oct 14 and Oct 22 with typical daily index volume. These were **100% authentic exchange trading sessions**.
2. **Individual stock prices were corrupted by upstream scraper injection:** In the individual stock CSVs, quotes from October 2024 (2 years prior) were mistakenly written into the 2026 rows (e.g., OGDC recorded at 167 PKR instead of ~305 PKR, SYS recorded at 414 PKR instead of ~112 PKR).
3. **The Calendar Distortion Error:** When the evaluation script deleted rows from Oct 14 to Oct 22 (`sub[~((sub["dt_str"] >= "2026-10-14") & (sub["dt_str"] <= "2026-10-22"))]`), it excised 7 authentic market days from the time series.
4. Consequently, the row indexed as the "10th clean session" (`2026-10-26`) was actually the **17th trading session** after October 1!
5. Evaluating a 10-day predictive model on day 17 represents a **+70% horizon mismatch**.

### 4.3 True Verification Dates
- **True 5th Trading Session:** **October 8, 2026** (Offset +5). Clean, verified across all stocks.
- **True 10th Trading Session:** **October 15, 2026** (Offset +10). In the real market, this session occurred, but local stock quotes are corrupt.
- **True 20th Trading Session:** **October 29 or 30, 2026**. This session occurred in the real world, but is completely missing from the local database due to a data feed gap between Oct 27 and Nov 4.

---

## SECTION 5: MODEL PROVENANCE & TRAINING CUTOFF AUDIT

We extracted the serialized parameters, feature schemas, and training histories of all candidate models:

```
=================================================================================================
                                    MODEL PROVENANCE AUDIT
=================================================================================================
Model Checkpoint:       candidate_5d_tn.joblib
  • Estimator:          HistGradientBoostingClassifier
  • Task Formulation:   3-Class Multi-Classification (['Bearish', 'Neutral', 'Bullish'])
  • Modality:           Technical + News Sentiment (T+N, 63 feature columns)
  • Temperature:        0.627515 (Post-hoc logit scaling)
  • Training Boundary:  Expanding fold ending 2024-12-31
  • OOS Status:         Genuine out-of-sample relative to 2024 training cutoff.

Model Checkpoint:       candidate_10d_tnh.joblib
  • Estimator:          HistGradientBoostingClassifier
  • Task Formulation:   3-Class Multi-Classification (['Bearish', 'Neutral', 'Bullish'])
  • Modality:           Technical + News + HMM Regime (T+N+H, 66 feature columns)
  • Temperature:        0.625785 (Post-hoc logit scaling)
  • Training Boundary:  Expanding fold ending 2024-12-31
  • OOS Status:         Genuine out-of-sample relative to 2024 training cutoff.

Model Checkpoint:       candidate_20d_tfn.joblib
  • Estimator:          HistGradientBoostingClassifier
  • Task Formulation:   Binary Classification (['Down', 'Up'])
  • Modality:           Technical + Fundamental + News (T+F+N, 75 feature columns)
  • Temperature:        0.573567 (Post-hoc logit scaling)
  • Training Boundary:  Expanding fold ending 2024-12-31
  • OOS Status:         Genuine out-of-sample relative to 2024 training cutoff.

Model Checkpoint:       investopak_production_models.pkl
  • Estimator:          HistGradientBoostingClassifier (Classification) + Regressor
  • Task Formulation:   3-Class Multi-Classification (['Bearish', 'Sideways', 'Bullish'])
  • Modality:           Pure Technical (65 features)
  • Training Data:      Trained 2026-11-09 on only 4 stocks and 3,639 total rows.
  • Feature Schema:     Incompatible with fusion technical panel (64/65 features missing).
=================================================================================================
```

---

## SECTION 6: PROBABILITY CORRECTNESS & CONFIDENCE < 0.50

### 6.1 Inspection of Low Binary Confidence Values
In `challenge_predictions.json`, the reported binary confidence values were frequently below 0.50:
- **OGDC (Test A, 5d Binary):** Predicted `DOWN`, reported confidence = **0.2939**
- **FFC (Test A, 5d Binary):** Predicted `DOWN`, reported confidence = **0.3322**
- **OGDC (Test A, 10d Binary):** Predicted `DOWN`, reported confidence = **0.3788**
- **FFC (Test A, 10d Binary):** Predicted `DOWN`, reported confidence = **0.3344**

### 6.2 The Mathematical Violation
In statistical decision theory, for a binary decision $Y \in \{0, 1\}$, confidence is formally defined as the probability of the chosen class:
$$\text{Confidence} = P(Y = \hat{y}) \ge 0.50$$

Reporting a confidence of **0.2939** for a predicted event means:
1. The model estimated a **70.61% probability that the event would NOT happen**!
2. Specifically, in the 3-class distribution for OGDC:
   $$P(\text{Neutral}) = 0.5676, \quad P(\text{Bearish}) = 0.2939, \quad P(\text{Bullish}) = 0.1385$$
3. The model assigned over **56.7% probability to the Neutral class** (price staying within $\pm 2.0\%$).
4. The heuristic code ignored the dominant Neutral class, observed that $0.2939 > 0.1385$, declared the direction to be "DOWN", and copied the raw 3-class probability `0.2939` into the binary confidence field.
5. If evaluated properly as a conditional directional probability:
   $$P(\text{Bearish} \mid \text{Bearish or Bullish}) = \frac{0.2939}{0.2939 + 0.1385} = 0.6797 \ (67.97\%)$$
6. Leaving confidence un-normalized at 0.2939 misrepresented the model's actual probabilistic stance and presented a mathematically incoherent confidence score.

---

## SECTION 7: 20-DAY OUTCOMES & DATABASE TRUNCATION

### 7.1 Local Database vs. Real-World Reality
The previous report marked all 20-day clean outcomes as:
`"PENDING (only 13-17 clean trading sessions elapsed)"`

This claim conflated two distinct issues:
1. **Real-World Timeline:** Today is November 23, 2026. From October 1, 2026 to November 23, 2026, **38 real-world trading sessions** have taken place on the Pakistan Stock Exchange. The 20-day horizon elapsed in late October 2026.
2. **Local Database Truncation:** The local historical CSVs and Parquet tables were extracted on November 16, 2026 and suffer from data gaps:
   - Oct 14–22 quotes are corrupted.
   - Oct 28 to Nov 3 quotes are missing entirely.
   - Data for HBL, SYS, LUCK, and FFC terminates on Nov 11 (only 13 clean rows post-Oct 1).
   - Data for OGDC terminates on Nov 16 (only 15 clean rows post-Oct 1).

**Forensic Finding:**  
The 20-day clean outcome is not "pending in time." It is **uncomputable from the local database** due to missing local historical records. Treating missing local database rows as proof that market sessions have not yet occurred is a methodological failure.

---

## SECTION 8: RETROSPECTIVE VS. PROSPECTIVE EVALUATION & SELECTION BIAS

### 8.1 Retrospective (Ex-Post) Holdout Evaluation (Test A)
- Cutoff Date: `2026-10-01`
- Generation Date: November 23, 2026
- Even though models were trained on historical folds up to 2024, the evaluation was performed **retrospectively after the entire market trajectory was already fully realized and visible**.
- The choice to excuse corrupted rows, the selection of the clean calendar cutoff at Oct 26, and the binary thresholding heuristic were all designed *ex-post* with full knowledge of realized October prices.

### 8.2 Prospective Forward-Tracking (Test B)
- Cutoffs: `2026-11-11` and `2026-11-16`
- These predictions were logged prospectively relative to the local dataset cutoff.
- However, because today is November 23, 2026, roughly 8 real-world trading sessions have already taken place since November 11. These outcomes are pending solely because the local database has not been refreshed with post-Nov 16 PSX daily quotation sheets.

### 8.3 Selection Bias
The five equities chosen (`OGDC`, `HBL`, `SYS`, `LUCK`, `FFC`) are all mega-cap index constituents with high market beta. When the KSE-100 corrected by over 6,000 points in October 2026, these five stocks moved in near-perfect lockstep. Selecting five highly correlated, high-beta assets during a systemic market correction created massive cross-sectional correlation bias, completely invalidating any claim that the model demonstrated generalized, independent predictive skill across diverse market environments.

---

## SECTION 9: CORRECTED METRICS & CONFUSION MATRICES

### 9.1 Rigorous Metric Recalculation (Test A Clean Horizon)

Only two genuine, verifiable prediction tasks exist on verified clean data:
1. **5-Day Three-Class Forecast (Candidate Model `candidate_5d_tn.joblib`):** Exit date `2026-10-08` (+5 sessions).
2. **Derived 5-Day Directional Forecast:** Exit date `2026-10-08` (+5 sessions).

#### Corrected 5-Day Three-Class Evaluation ($N=5$):
- **Accuracy:** $3 / 5 = \mathbf{60.0\%}$
- **Balanced Accuracy:** $33.3\%$
- **Macro-F1:** $0.462$
- **Multi-Class Brier Score:** $0.341$
- **Comparison to Majority Baseline (All Neutral):** $60.0\%$ vs $100.0\%$ (**-40.0% deficit**)
- **Comparison to Uniform Random Guessing:** $60.0\%$ vs $33.3\%$ (**+26.7% edge**)

```
                 PREDICTED
              Bearish  Neutral  Bullish   Total
ACTUAL
Bearish          0        0        0        0
Neutral          2        3        0        5
Bullish          0        0        0        0
Total            2        3        0        5
```

#### Corrected 5-Day Directional Evaluation ($N=5$):
- **Raw Directional Matches:** $5 / 5 = \mathbf{100.0\%}$
- **Always-DOWN Baseline Accuracy:** $5 / 5 = \mathbf{100.0\%}$
- **Excess Skill Over Naive Baseline:** $\mathbf{0.0\%}$
- **Mean Reported Confidence:** $0.378$ (Un-normalized probability of minority class)

```
                 PREDICTED
               DOWN      UP      Total
ACTUAL
DOWN             5        0        5
UP               0        0        0
Total            5        0        5
```

---

## SECTION 10: DEFINITIVE FORENSIC VERDICT & RECOMMENDATIONS

### 10.1 Verdict on Reported Figures
1. **100% Binary Accuracy:** **REJECTED.** It is an uninformative statistical artifact of testing derived predictions on five co-moving stocks during a general market downturn. The model provided zero excess accuracy over an uninformative Always-DOWN rule.
2. **80% Aggregate Clean Accuracy:** **REJECTED.** It improperly lumped together derived binary scores with 3-class forecasts, measured 10-day predictions on day 17, and ignored the complete breakdown of the 20-day production model.
3. **Genuine Predictive Skill:** **UNPROVEN.** The model successfully aligned with macroeconomic selling pressure (partly driven by HMM regime probabilities), but completely failed to demonstrate cross-sectional stock selection or independent binary classification ability.

### 10.2 Mandatory Engineering Corrections Required Before Deployment
1. **Eliminate Derived Pseudo-Binary Models:** If binary forecasts are required for FYP-2, train dedicated binary classifiers ($Y = \mathbb{I}(\text{Return} > 0)$) optimizing Log-Loss or Brier score. Do not generate derived binary labels from 3-class models using threshold heuristics.
2. **Fix Feature Pipeline Schema Alignment:** Immediately reconcile the 65 technical feature columns required by `investopak_production_models.pkl` with `track_a_technical_panel.parquet` to eliminate zero-padding fallbacks.
3. **Repair Upstream Scraper Ingestion:** Purge the 2024 quote re-injection in `individual_stocks_history` for October 14–22, 2026, and ingest the missing dates (Oct 28 to Nov 3) directly from official PSX Daily Quotations.
4. **Standardize Probability Normalization:** Ensure all reported binary confidences satisfy $P \ge 0.50$ via proper probability conditioning: $P(\text{DOWN}) = \frac{P(\text{Bearish})}{P(\text{Bearish}) + P(\text{Bullish})}$.
5. **Enforce Cross-Sectional Independence in Audits:** Test real-world prediction challenges on a stratified universe containing both positive-beta and negative-beta assets across multiple sectors, ensuring the test set contains both positive and negative realized returns.
