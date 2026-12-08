# InvestOPak — FYP-1 Final Report Evidence: Master Summary

**Project:** InvestOPak (Project ID: `F26-014`)  
**Institution:** FAST-NUCES Islamabad  
**Student:** Immad Baber (`23i-3062`)  
**Supervisor:** Dr. Atif Aftab Jillani  
**Audit Date:** 2026-12-05  

---

## 1. Executive Summary of Verified Repository State

InvestOPak is a **layered modular monolith with selective offline/microservice components** implementing the **FYP-1 quantitative analysis foundation** for the Pakistan Stock Exchange (PSX): technical analysis (15+ indicator families, 20+ candlestick patterns), Genetic Algorithm (GA) parameter optimization, 3-state Gaussian HMM regime detection, point-in-time (PIT) fundamental analysis, FinBERT news sentiment analysis, investment risk scoring, multimodal conflict detection, and calibrated multi-horizon forecasting (`5D`, `10D`, `20D`).

**Key Verified Facts:**
- **Canonical Dataset:** `508` eligible PSX equities (`>= 252` sessions), `1,169,561` raw OHLCV bars (`2000-08-15` to `2026-12-04`), `1,159,893` resolved 20D training samples, SHA-256 `5e5e3c001c28a360cf8c42d3fe5b46596b71534a528aac4a4f5011f68dc8a0e7`.
- **Active Forecasting Models:**
  - `candidate_5d_tn.joblib` (`63` features, `T+N`, `43.65%` OOS 3-class, LL `1.0622`, ECE `0.0077`)
  - `candidate_10d_tnh.joblib` (`66` features, `T+N+KSE100-Proxy`, `40.46%` OOS 3-class, LL `1.0774`, ECE `0.0026`)
  - `candidate_20d_tfn.joblib` (`75` features, `T+F+N`, `54.81%` OOS binary, LL `0.6928`, ECE `0.0494`)
  - `investopak_production_models.pkl` (`65` features, `508` equities, `38.47%` OOS 3-class; continuous regressor is diagnostic-only and not used in recommendations)
- **Automated Tests:** `132 passed, 8 skipped` in Python 3.14 (`hmmlearn` tests skipped); `137 passed, 0 skipped, 0 failed` in canonical Python `3.12.10` with `hmmlearn==0.3.3` (per `docs/reports/FINAL_FYP1_FREEZE_REPORT.md`).
- **FYP-2 Scope:** LLM reasoning, RAG, `pgvector` knowledge base, and multi-agent orchestration are **not implemented** in FYP-1 (only PostgreSQL schema placeholders `research.document_chunks` / `research.chunk_embeddings` and stubbed/frozen `InvestOPak/backend/agents/*` exist).

---

## 2. Missing Information, Inconsistent Claims & Items Requiring Student Confirmation

1. **Original 241-Page Mid-Report Requirement IDs:** The original Mid-Report document (`.docx`/`.pdf`) and its exact Requirement IDs (e.g., `REQ-*`, `UC-*`) are **not** stored in the Git repository. `04_Requirements_and_Traceability.md` provides a complete functional inventory mapped to code, endpoints, and tests so the student can map them to the Mid-Report IDs manually.
2. **Pre-October 14, 2026 Frontend Revision:** Detailed UI screenshots from before October 14, 2026 are not stored in the repo; `02_UI_Improvements_and_Feedback.md` documents all post-Oct-14 UI commits (`git log --since="2026-10-14" -- InvestOPak/frontend/`) and provides a screenshot checklist.
3. **Individual Team Contributions (Immad Baber, Taha Salam, Manahil):** Git commit history shows branch merges (`feat/taha-calibration-ci`, `immad`, `manahil`), but exact non-Git task splits (e.g., manual news labeling, UI mockups, report writing) require student confirmation in `09_Project_Management_and_Contributions.md`.
4. **External / GenAI Tool Usage (Form 13):** `10_GenAI_Tool_Disclosure.md` documents evidenced libraries/models (`ProsusAI/finbert`, `scikit-learn`, `hmmlearn`, `shap`, `TradingView` removal) and AI coding assistance (Antigravity / Gemini, plus any ChatGPT/Claude usage), marked for student confirmation.
5. **Live Browser DevTools Verification:** Static HTML serving and Node `v24.20.0` JS syntax checks passed, but interactive Chrome DevTools inspection was skipped on the host due to absent `DevToolsActivePort`.
6. **PostgreSQL Operational Minor-Ticker Sync:** Operational `market.price_bars` still retains un-stitched `4`-bar histories for ~27 minor tickers; offline training/evaluation uses `use_postgres=False` against canonical CSVs.
