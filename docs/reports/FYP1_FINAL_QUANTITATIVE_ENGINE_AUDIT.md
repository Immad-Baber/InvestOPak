# InvestOPak — FYP1 Final Quantitative Engine Completion Audit

**Audit Date**: November 28, 2026  
**Scope**: Read-only forensic audit of the quantitative engine (`InvestOPak/backend/`, `independent_forecasting_v2/`, `investopak_fusion_research/`, `module 2 news sentiment analysis/`) against the FYP1 Mid Architecture for FYP1 Final readiness.  
**Constraint Compliance**: Zero code modified, zero models retrained, zero files deleted, zero pushes to GitHub.

---

## 1. Executive Summary & Overall Component Classification

| Quantitative Subsystem | Classification | Production Readiness | Summary of Source-Code Evidence |
| :--- | :---: | :---: | :--- |
| **Technical Indicator Engine** | **Implemented** | Ready | `InvestOPak/backend/technical_engine.py`, `indicators.py`, `stage4_features.py` (52/60 features) |
| **Fundamental Analysis Engine** | **Implemented** | Ready | `InvestOPak/backend/fundamental_engine.py`, `db/seed_all_fundamentals.py` (2,421 PIT statements) |
| **FinBERT News Sentiment** | **Partially Implemented** *(in live ML inference)* | News UI Ready / ML Panel Static | `module 2 news sentiment analysis/` (`stacked_calibrator_v1.joblib`) & `backend/news.py` live RSS are **implemented**, but `candidate_*.joblib` inference reads static `track_c_news_panel.parquet` (ends 2026-11-16, 1.83% 7D company coverage). |
| **HMM Market Regime Detection** | **Implemented** *(with proxy caveat)* | Ready | `InvestOPak/backend/regime.py` fits a genuine 5-seed 3-state Gaussian HMM; however `candidate_10d_tnh.joblib` (`train_and_serialize_candidate_models.py:L94-L103`) uses a KSE-100 20D `±2%` momentum threshold proxy. |
| **Multimodal Fusion & 5D/10D/20D Forecasting** | **Implemented** *(with calibration caveat)* | Ready | `backend/model_registry.py` serves `candidate_5d_tn.joblib` (63 feats), `candidate_10d_tnh.joblib` (66 feats), `candidate_20d_tfn.joblib` (75 feats). *Caveat*: in-sample 2024 temperature fit & `±2.0%` vs `±1.5%` 5D label doc mismatch. |
| **Walk-Forward Evaluation & Calibration** | **Implemented** | Ready | `investopak_fusion_research/run_final_multi_horizon_audit.py`, `backend/calibration.py` |
| **Investment Risk Module** | **Partially Implemented** | **Missing Dedicated Module** | Volatility (`vol_20d`), `atr_14`/`natr_14`, and `rolling_beta_60d` exist as **ML features**; `sharpe` and `max_drawdown` exist **only in backtesting** (`backtest.py`). **VaR, Expected Shortfall (CVaR), Sortino, Downside Deviation (in live API), and a unified Risk Score/API are MISSING.** |
| **Market & Sector Context Module** | **Partially Implemented** | Partial | KSE-100 trend, relative strength (`rel_ret_20d/60d_vs_kse100`), rolling beta, and breadth exist in `track_a_technical_panel.parquet`. **Cross-sectional ranks (`cs_rank_*`) are research-only; stock-market correlation, sector momentum indices, and a dedicated Sector Context API are MISSING.** |
| **Rule-Based Conflict Detector** | **Partially Implemented** | Fragmented | Rules exist across 3 disconnected places: `backend/conflicts.py` (5 rules), `backend/model_registry.py:L682-L697` (5 inline rules), and `agents/critic_agent.py` (FYP2 prototype). **No unified production conflict detector checks Technical vs Fundamental, Tech vs News, or Confidence vs Risk.** |
| **Recommendation Synthesizer (BUY/HOLD/SELL)** | **Missing** *(in active UI)* / **Prototype** *(in FYP2 agent)* | **Gap for FYP1 Final** | Active `backend/recommender.py` only recommends **which indicators to display** (`ema`, `rsi`, etc.), NOT `BUY/HOLD/SELL`. `production_decision/service.py` outputs `score = P(Bull) - P(Bear)` rankings. Only `agents/orchestrator.py:L275-L303` prototypes `STRONG_BUY/ACCUMULATE/HOLD/REDUCE/AVOID`. |
| **Genetic Algorithm (GA)** | **Implemented** *(Offline / Background)* | Keep Offline | `backend/ga.py` + `ga_worker.py` optimize 15 indicator parameters + 8 indicator bits using Sharpe minus drawdown/turnover penalties. `service.py:L116` loads cached `docs/ga_results/{ticker}.json` (non-blocking), **not** coupled to the 5D/10D/20D ML checkpoints. |

---

## 2. Detailed Companion Audit Reports

1. [**Risk Module Audit**](RISK_MODULE_AUDIT.md) — Exact formulas, line numbers, feature vs investment risk gap, and minimum FYP1 Final risk module spec.
2. [**Market & Sector Context Audit**](MARKET_AND_SECTOR_CONTEXT_AUDIT.md) — KSE-100 context, sector performance/momentum, cross-sectional ranks, and HMM boundary.
3. [**Rule-Based Conflict Detector Audit**](CONFLICT_DETECTOR_AUDIT.md) — Matrix of all 6 required conflict pairs across `conflicts.py`, `model_registry.py`, and `critic_agent.py`.
4. [**Recommendation Synthesizer Audit**](RECOMMENDATION_SYNTHESIZER_AUDIT.md) — Prediction vs decision-making distinction, `recommender.py` vs `production_decision` vs `orchestrator.py`.
5. [**FYP1 Final Completion Roadmap**](FYP1_FINAL_COMPLETION_ROADMAP.md) — Verification of GA, Forecasting Engine discrepancies (52 vs 60 features, leakage, 5D threshold, accuracy splits, news sparsity, FinBERT integration), Agent 1/2/3 readiness, and prioritized FYP1 Final action plan.
