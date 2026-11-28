# InvestOPak — HMM Market Regime Forensic Verification (FYP1 Final)

**Audit Target:** `InvestOPak/backend/regime.py` vs. `investopak_fusion_research/train_and_serialize_candidate_models.py` (`candidate_10d_tnh.joblib`).

---

## 1. Two Distinct Regime Implementations Discovered
1. **Genuine Gaussian HMM (`InvestOPak/backend/regime.py`)**:
   - **Algorithm**: 5-seed (`[42, 43, 44, 45, 46]`), 3-state diagonal-covariance `GaussianHMM(covariance_type="diag", n_iter=200, tol=1e-3, min_covar=1e-3)` (with a pure-statistical fallback when `hmmlearn` is unavailable).
   - **Input Features**: Volatility-scaled KSE-100 log-return momentum (`mom10`, `mom20` divided by 250-day rolling volatility `normal_vol`, z-scored).
   - **State Mapping**: States sorted by mean `mom20` into `Bearish` (0), `Sideways` (1), `Bullish` (2).
   - **Causality Note**: `detect(ticker, df, asof=None)` truncates `df <= asof` before fitting, so it does not use observations after `asof`; however, within the truncated window `<= asof`, `predict_proba` runs full-sequence forward-backward smoothing rather than causal forward-only filtering.

2. **10D Forecasting Model (`candidate_10d_tnh.joblib`) Momentum Proxy**:
   - **Exact Features**: `hmm_regime_bull`, `hmm_regime_bear`, `hmm_regime_sideways`.
   - **Actual Definition** (`train_and_serialize_candidate_models.py` & `model_registry.py`): Deterministic 20-day KSE-100 return (`close_t / close_{t-20} - 1.0`) thresholded at `> +2.0%` (`bull`), `< -2.0%` (`bear`), and `[-2.0%, +2.0%]` (`sideways`).
   - **Conclusion**: `candidate_10d_tnh.joblib` uses a deterministic momentum proxy, **not** the Gaussian HMM in `backend/regime.py`. Per FYP1 Final scientific integrity rules, the proxy is documented accurately as a 20D momentum proxy and is never renamed as HMM.
