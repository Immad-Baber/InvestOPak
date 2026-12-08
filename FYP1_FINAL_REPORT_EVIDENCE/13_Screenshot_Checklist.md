# 13 — Final Report Screenshot Checklist

Start `uvicorn backend.main:app --port 8000` in `InvestOPak/` and capture:

| # | Filename | Page / Terminal | Steps to Reproduce | Expected Visible Result | Chapter |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `01_login_auth.png` | `login.html` | Open `/login.html` | Clean login UI wired to `/api/auth/*` | Ch. 4/6 (UI) |
| 2 | `02_dashboard_overview.png` | `dashboard.html` | Open `/dashboard.html` | Standardized sidebar, KSE-100 regime, live quotes & news | Ch. 2/6 (UI) |
| 3 | `03_forecasting_lab_ogdc.png` | `forecasting-lab.html` | Select `OGDC`, run analysis | `5D/10D/20D` calibrated probs, `508 Eligible Equities`, `38.47% OOS`, SHAP chart | Ch. 2/7 (UI & ML) |
| 4 | `04_pattern_terminal.png` | `pattern-terminal.html` | Select `OGDC` or `LUCK` | Native candlestick chart, isolated volume, 20-pattern markers | Ch. 2/6 (UI) |
| 5 | `05_stock_details_conflicts.png` | `stock-details.html` | Open `OGDC` details | Technical, Fundamental, Risk, Conflicts & synthesized Recommendation | Ch. 5/6 |
| 6 | `06_pytest_pass.png` | Terminal | Run `python -m pytest tests/ -q` | `132 passed, 8 skipped` (Py 3.14) or `137 passed, 0 failed` (Py 3.12) | Ch. 8 (QA) |
| 7 | `07_leakage_audit_json.png` | `GENUINE_LEAKAGE_AUDIT_RESULTS.json` | Open JSON in editor | `max_diff = 0.0`, `synthetic_positive_control_detected: true` | Ch. 7/8 |
