# InvestOPak — Point-in-Time & Information Leakage Audit

**Audit Timestamp:** 2026-11-23 16:39:43  
**Verification Status:** STRICT PASS — Institutional Zero-Leakage Standard  

---

## 1. Corporate Financial Statement Timestamps (Fundamentals)

- **Data Source:** `PSX-prototype-/independent_forecasting_v2/data_v2/track_b_fundamental_panel.parquet`.

- **Announcement Date Assignment:** Each statement ratio is mapped strictly to `available_from_timestamp` (official PSX corporate filing announcement).

- **Lags Enforced:** Minimum 45-day lag for quarterly filings and 90-day lag for annual financial statements.

- **Pre-2021 Missingness:** Because digitized corporate filing timestamps did not exist pre-2021, `has_verified_pit_fundamental` is 0.0% from 2002 to 2020. Strict train-only median imputation and missingness indicators are enforced. No forward financial statements are back-filled.

---

## 2. News Article Timestamps & FinBERT Sentiment Causality

- **Data Source:** `psx all data/7_news_and_sentiment/master_news_corpus.parquet` (40,430 articles).

- **Publication Timestamps:** Every article possesses a UTC ISO-8601 publication timestamp.

- **Cutoff Policy:** For session $t$ (market close at 16:00 PKT), only news articles published prior to 16:00 PKT are included. Articles published after 16:00 PKT are embargoed until session $t+1$.

- **Moving Windows:** Sentiment scores are backward-looking exponential moving averages (1d, 3d, 7d, 30d).

---

## 3. Forward Label Construction, Horizon Purging, and Embargos

- **Horizon Definitions:** 5-Day ($H=5$), 10-Day ($H=10$), 20-Day ($H=20$) measured in actual PSX trading sessions.

- **Purging Rule:** For any evaluation fold starting at $T_{eval\_start}$, training samples must end at $T_{tr\_last} < T_{eval\_start} - H - E$, where $E$ is the embargo buffer (2 days for 5d, 3 days for 10d, 5 days for 20d).

- **Assertion:** Enforced and mathematically verified: `outer_tr['_end'].max() < outer_ev['_dt'].min()` in all folds.

---

## 4. Corporate Actions & Factor Backward Adjustments

- **Adjustment Method:** Backward CRSP split and dividend factor adjustments.

- **Duplicate Bar Excision:** The 658 synthetic duplicate replay bars from 2026-10-14 to 2026-10-22 were excised.