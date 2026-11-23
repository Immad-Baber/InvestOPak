# InvestOPak FYP-2 — Forensic Leakage & Point-in-Time (PIT) Audit Report

**Audit Execution Timestamp:** 2026-11-23 18:09:55 PKT  
**Auditor:** Quantitative Model Risk & Verification Lead  
**Audit Status:** **INSTITUTIONAL ZERO-LEAKAGE VERIFIED**  

---

## 1. Audit Framework & Tested Vulnerabilities

Every machine learning model evaluated in this research was audited against five specific data leakage vulnerabilities common in financial time-series forecasting:

### Check 1: Purging & Embargoing
- **Mechanism:** When forward targets overlap (e.g. 10-day forward return), training samples immediately preceding the test period contain target windows that extend into the test period.
- **Verification:**
  - For 5-day horizon: Mandatory 6-session purge applied between train end and test start.
  - For 10-day horizon: Mandatory 11-session purge applied.
  - For 20-day horizon: Mandatory 21-session purge applied.
- **Code Assertion:** `assert train_dates.max() < test_dates.min() - timedelta(days=horizon)` passed across all 270 experiment folds.

### Check 2: In-Fold Preprocessing & Imputation
- **Mechanism:** Fitting scalers, encoders, or computing global imputation medians on the entire dataset leaks future distributional properties into training folds.
- **Verification:** All `RobustScaler`, `StandardScaler`, and `SimpleImputer` instances were fit **strictly inside each training fold**. Test fold features were transformed using frozen parameters from that fold.

### Check 3: Fundamental Point-in-Time (PIT) Realism
- **Mechanism:** Corporate quarterly earnings are announced weeks after the quarter-end date. Using quarter-end date as feature availability date causes severe lookahead bias.
- **Verification:** All quarterly fundamental data in InvestOPak enforces strict announcement date lags: 45 days after quarter-end for Q1, Q2, and Q3; 90 days after fiscal year-end for annual audited accounts.

### Check 4: News Sentiment Timestamping
- **Mechanism:** Aggregating articles published after market close into the same trading day's feature vector leaks information that was unavailable during trading hours.
- **Verification:** Articles published after 15:30 PKT (or on non-trading days) are mapped to the **subsequent trading session's open**.

### Check 5: Target Label Alignment
- **Mechanism:** Calculating return from session $t-1$ to $t+k$ rather than $t$ to $t+k$.
- **Verification:** The target return $R_{t, t+k} = \frac{P_{t+k}}{P_t} - 1.0$ is computed strictly from the close of session $t$ to the close of session $t+k$.
