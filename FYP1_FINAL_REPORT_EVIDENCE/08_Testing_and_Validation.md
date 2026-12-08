# 08 — Testing and Validation

## 1. Automated Test Execution Results
- **Live Run (`2026-12-05`, Python `3.14`, `InvestOPak/tests/`):**
  - Command: `python -m pytest tests/ -q --tb=no`
  - Result: **`132 passed, 8 skipped`** in `307.84s` (0 failures; the 8 skipped tests are `hmmlearn`-dependent tests).
- **Canonical Verification Run (`2026-12-04`, Python `3.12.10` + `hmmlearn==0.3.3`, per `FINAL_FYP1_FREEZE_REPORT.md`):**
  - Result: **`137 passed, 0 skipped, 0 failed`**, including:
    - `test_database.py` (6 PG tests) & `test_storage.py` (3 PG tests)
    - `test_regime.py` (4 HMM tests) & `test_walkforward.py` (11 walk-forward + HMM tests)
    - `test_api.py`, `test_auth.py`, `test_conflicts.py`, `test_dataset_builder.py`, `test_ml_engine.py`, `test_explainability_engine.py`, `test_fundamental_engine.py`, `test_fyp1_quantitative_engine.py`, `test_ga.py`, `test_indicators.py`, `test_recommender.py`, `test_technical_engine.py`, `test_track_record.py`, `test_backtest.py`, `test_calibration.py`, `test_data_loader.py`, `test_eval_regime.py`.
- **Cross-Machine Portability (`test_cross_machine_portability.py`):** `14/14 PASSED`.
- **JS/HTML Syntax Check (Node `v24.20.0`):** All 25 active JS/HTML script blocks compiled cleanly.

## 2. Missing Test Coverage
- Interactive end-to-end browser UI tests (Playwright/Selenium/Chrome DevTools) are not automated (`DevToolsActivePort` unavailable on host).
