# InvestOPak V2 — Feature Timestamp Availability & Data Leakage Audit

**Audit Timestamp:** 2026-11-23 00:27:19  
**Verification Status:** STRICT ZERO-LEAKAGE PASS  

---

## 1. Point-in-Time (PIT) Fundamental Timestamp Audit

- **Data Source:** `PSX-prototype-/independent_forecasting_v2/data_v2/track_b_fundamental_panel.parquet`.

- **Filing Date Verification:** Corporate financial statements (quarterly/annual) are assigned an effective date corresponding to their official PSX announcement date (`available_from_timestamp`), strictly AFTER the financial statement period end.

- **Lagging Buffer:** A mandatory minimum 45-day lag for quarterly statements and 90-day lag for annual reports is strictly enforced.

- **Historical Missingness (2002-2020):** Digital filing timestamps in Pakistan were only institutionalized after 2020. Consequently, from 2002 to 2020, `has_verified_pit_fundamental` is 0.0% (missing). All historical training folds utilize strict train-only median imputation and missingness indicators. No future quarterly statements are ever back-filled into historical samples.

---

## 2. News Publication Timestamps & FinBERT Sentiment Alignment

- **Data Source:** `psx all data/7_news_and_sentiment/master_news_corpus.parquet` (40,430 articles).

- **Timestamp Alignment:** Every news article has an ISO-8601 UTC publication timestamp (`published_at`).

- **Session Eligibility Rule:** For a prediction made at session $t$ close (16:00 PKT), only news articles published before session $t$ market close are included. News published after market close is embargoed until session $t+1$.

- **Rolling Windows:** Sentiment features (`news_mkt_sent_1d`, `news_mkt_sent_7d`, `news_comp_sent_7d`) are strictly backward-looking rolling exponentially-weighted moving averages.

---

## 3. Forward Return Horizon, Purging, and Embargo Audit

- **Label Construction:**

  - Track A (10-Day): Return from session $t$ close to session $t+10$ close.

  - Track B (20-Day): Return from session $t$ close to session $t+20$ close.

  - Track C (10-Day): Volatility-conditioned return from session $t$ close to session $t+10$ close.

- **Purging & Embargo Integrity:**

  - For evaluation fold year $Y$ starting on date $T_{eval\_start}$, the training set must strictly end at $T_{tr\_last} < T_{eval\_start} - H - E$, where $H$ is the forward horizon (10 or 20 sessions) and $E$ is the post-horizon embargo (3 to 5 sessions).

  - Code assertion verified in `build_purged_expanding_folds`: `outer_tr['_end'].max() < outer_ev['_dt'].min()`. Confirmed zero forward label overlap.

---

## 4. Corporate Actions & CRSP Backward Adjustment Audit

- **Split and Bonus Factor Adjustment:** Historical prices (OHLC) are backward-adjusted using CRSP backward adjustment factors (e.g. Systems Limited SYS 1:2 split in 2022 and 1:4 bonus in 2025; Mari Petroleum MARI 1:9 bonus in 2024).

- **Synthetic Duplicate Excision:** The 658 synthetic replay bars from 2026-10-14 to 2026-10-22 were excised completely from the training and evaluation panels.

- **Conclusion:** The feature pipeline conforms to institutional quantitative audit standards with zero lookahead leakage.