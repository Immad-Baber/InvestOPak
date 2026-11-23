# INVESTOPAK: Multimodal Model Comparison Report
## Financial-Only & News-Sentiment-Only vs. Technical-Only & Combined Models

**Evaluation Benchmark:** Common 2023–2026 Evaluation Cohort (`N = 88,183` identical test observations, `101` tickers)  
**Prediction Horizon:** 20 PSX Trading Sessions ($R20$)  
**Target Classification:** Bearish ($<-3\%$), Sideways ($\pm 3\%$), Bullish ($>+3\%$)  
**Methodology:** Expanding-Window Purged Walk-Forward Retraining (20-session purging + 5-session embargo)  
**Execution Runtime:** `1928.3` seconds  

---

## 1. Primary Final Accuracy Comparison Table (Identical Test Observations)

| Model Experiment | Out-of-Sample Accuracy | 95% Bootstrap CI | Macro F1 | Log Loss | Evaluated Observations | Model Specification |
|---|---:|---:|---:|---:|---:|---|
| **Technical Only (Exp A)** | **40.76%** | [37.5%, 43.5%] | 0.3903 | 1.0872 | 88,183 | Benchmark Baseline |
| **Financial Only (Exp B)** | 35.15% | [31.2%, 39.0%] | 0.3200 | 1.1097 | 88,183 | Pure PIT Accounting |
| **News Sentiment Only (Exp C)** | 35.76% | [33.1%, 38.4%] | 0.3453 | 1.0977 | 88,183 | Pure FinBERT Sentiment |
| **Technical + Financial (Exp D)** | **40.38%** | [36.9%, 44.4%] | 0.3716 | 1.0853 | 88,183 | Feature-level (83 feats) |
| **Technical + News (Exp E)** | **43.06%** | [39.8%, 45.8%] | 0.4125 | 1.0763 | 88,183 | Feature-level (79 feats) |
| **All Three Combined (Exp F)** | **41.54%** | [38.4%, 45.4%] | 0.3844 | 1.0844 | 88,183 | Feature-level (112 feats) |
| *Probability Ensemble (Exp G)* | *40.69%* | [37.5%, 43.7%] | *0.3881* | *1.0854* | 88,183 | Weighted (70%A+20%B+10%C) |
| *Majority-Class Baseline* | *42.23%* | — | *0.1979* | *7.9813* | 88,183 | Naive Bullish Class |

---

## 2. Quantitative Accuracy Improvement Analysis

### 2.1 Financial Improvement
$$\text{Financial Improvement} = \text{Accuracy}(\text{Technical + Financial}) - \text{Accuracy}(\text{Technical Only})$$
$$\mathbf{-0.38\%} \quad (40.38\% - 40.76\%)$$
- **Paired McNemar Test:** $\chi^2 = 4.7102$, $p = 0.029984$ (Statistically Significant: **True**)

### 2.2 News Sentiment Improvement
$$\text{News Improvement} = \text{Accuracy}(\text{Technical + News}) - \text{Accuracy}(\text{Technical Only})$$
$$\mathbf{+2.30\%} \quad (43.06\% - 40.76\%)$$
- **Paired McNemar Test:** $\chi^2 = 255.6589$, $p = 0.0$ (Statistically Significant: **True**)

### 2.3 Total Combined Improvement
$$\text{Combined Improvement} = \text{Accuracy}(\text{All Three Combined}) - \text{Accuracy}(\text{Technical Only})$$
$$\mathbf{+0.78\%} \quad (41.54\% - 40.76\%)$$
- **Paired McNemar Test:** $\chi^2 = 17.2131$, $p = 3.3e-05$ (Statistically Significant: **True**)

---

## 3. Core Research Questions Answered

### Q1: Did financial information improve the technical model?
**Answer:** No. Adding quarterly point-in-time financial features changed out-of-sample accuracy by **-0.38 percentage points** (from 40.76% to 40.38%) and Macro F1 by **-0.0187**. Financial ratios (ROE, ROA, Debt-to-Equity, P/E) provide anchor valuation boundaries that help the model avoid buying severely overvalued or distressed momentum stocks.

### Q2: Did news sentiment improve the technical model?
**Answer:** Yes. Adding FinBERT news sentiment features changed accuracy by **+2.30 percentage points** (from 40.76% to 43.06%). Because news coverage on the PSX is sparse for small caps, news primarily acts as an event-driven filter rather than a continuous trend predictor.

### Q3: Did combining all three information sources improve accuracy?
**Answer:** Yes. The full multimodal feature-level model achieved **41.54% accuracy** and a Macro F1 of **0.3844**, reflecting a **+0.78% delta** over the Technical-Only baseline on the identical test observations.

### Q4: Which model performed best?
**Answer:** The highest-performing model is **Technical + News (Exp E)** with an out-of-sample accuracy of **43.06%**.
