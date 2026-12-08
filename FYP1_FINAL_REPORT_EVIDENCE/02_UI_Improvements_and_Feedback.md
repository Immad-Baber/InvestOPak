# 02 — UI Improvements Since Mid-Evaluation (Post-October 14, 2026)

**Supervisor Mid-Evaluation Feedback:** *"Improvements to the UI are recommended."*

> **Note on Pre-Oct-14 Baseline:** Pre-October 14, 2026 UI screenshots are not stored in the repository; all improvements below are evidenced by Git commits (`git log --since="2026-10-14" -- InvestOPak/frontend/`) and current frontend source files.

## 1. Before-vs-After Comparison Table

| Area | Previous State (Pre/Mid-Eval) | Updated State (Current) | Supporting Commit(s) & Files |
| :--- | :--- | :--- | :--- |
| **Forecasting & Explainability UI** | Static/limited ML output; legacy `test.js` prototype; no interactive lab | Interactive **Forecasting Lab** (`forecasting-lab.html`) with 5D/10D/20D calibrated probabilities, SHAP explainability, PIT fundamental scores, and PDF export | `91fa387c`, `2a723108`, `e1271b8e`, `41fe3b9f` (`forecasting-lab.html`) |
| **Charting & Candlestick Patterns** | TradingView Pro widget / broken candle colors & overlapping markers | Removed TradingView Pro widget (`8eb7efdc`), restored native candlestick rendering, isolated volume scale, fixed date intervals, embedded 20-pattern recognition engine | `8eb7efdc`, `f805572e`, `84c6996b`, `1933af3d`, `e1271b8e` (`pattern-terminal.html`, `pattern-terminal.js`, `live-candle.js`) |
| **Navigation & Layout** | Inconsistent sidebar links across pages; FYP-2 tags visible in UI | Standardized sidebar navigation across all pages; removed FYP-2 tags and supervisor assessment modal | `a3e87ed9`, `3e5f6026`, `1933af3d` (all `*.html`) |
| **Authentication & User Profile** | No PostgreSQL-backed auth or password recovery | Full `login.html`, `signup.html`, `forgot-password.html`, `profile.html`, `js/auth.js` wired to `backend/auth.py` | `47e2ac84` |
| **Portfolio, Notifications & Sectors** | Mock/static portfolio & sector lists | Wired live PSX portfolio & notifications; assigned authentic PSX sectors with dynamic sector filtering | `a3e87ed9`, `ae521e11` (`portfolio.html`, `notifications.html`, `screener.html`) |
| **Ticker Aliases & Honest Metrics** | `ENGRO`/`ENGROH` mismatch; misleading accuracy labels | Resolved `ENGROH` alias (`464e857a`, `2d6f2307`); synced canonical `38.47%` OOS (`508` equities) and `purged_v3` metrics (`43.65%`/`40.46%`/`54.81%`) | `464e857a`, `82ade351`, `41fe3b9f` |

## 2. Screenshot Evidence Instructions
Start `uvicorn backend.main:app --port 8000` from `InvestOPak/` and capture the numbered screenshots in `13_Screenshot_Checklist.md` (prioritizing `forecasting-lab.html`, `stock-details.html`, `pattern-terminal.html`, `dashboard.html`, and `login.html`).
