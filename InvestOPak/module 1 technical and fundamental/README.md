# InvestOPak Module 1 — Technical + Fundamental ML Forecasting Engine (Module 0 `v1.0.1`)

A reproducible, leakage-free, explainable decision-support forecasting engine for the Pakistan Stock Exchange (PSX), strictly isolated inside `module 1 technical and fundamental/`.

> **Philosophy:** *"Automating the analysis, not the decision."* Quantitative research decision-support only; not financial advice or brokerage execution.

---

## 1. Architecture & Data Governance

- **Primary Data Source (Read-Only):** Module 0 `v1.0.1` verified artifacts (`module 0 data preparation and quality/artifacts/{cleaned,features,quarantined}/v1.0.1/`) accessed read-only via `data_sources/module0_loader.py` (`Module0ReadOnlyLoader`).
- **Strict Point-in-Time (PIT) Enforcement:** Zero observations with `fund_available_from_timestamp > prediction_timestamp` or unverified (`UNKNOWN` / `UNVERIFIED_ESTIMATE`) publication dates are permitted. Verified fundamental staleness is capped at `365` calendar days (with `180d`/`270d`/`365d`/`400d` sensitivity tested on validation).
- **Target Definition:** 20-trading-session **RAW-PRICE RETURN** (`(close[t+20] / close[t] - 1) * 100`) shifted strictly within `effective_ticker`. Verified corporate-action-adjusted prices are unavailable across full PSX history, so targets are explicitly labeled `RAW_PRICE_RETURN` and windows crossing unadjusted price discontinuities or trading suspensions (`>60` calendar days) are audited and excluded from primary evaluation (`1,619` rows) while evaluated in a separate sensitivity cohort.
- **Dual Independent Estimators:**
  1. **Task A (Direction Classification):** Separate `XGBClassifier` predicting `BULLISH (> +3%)`, `SIDEWAYS [-3%, +3%]`, `BEARISH (< -3%)` with validation-only temperature-scaling calibration.
  2. **Task B (Return Regression):** Separate `XGBRegressor` predicting continuous `expected_return_20d_pct`.
- **Chronological Purged Validation:** Synchronized `70% / 15% / 15%` Train / Validation / untouched Test split with `20`-session target-horizon purge + `5`-session embargo and explicit `max(target_end_date) < min(next_split_date)` verification, plus 4-fold expanding-window purged walk-forward CV.
- **Train-Only Preprocessing:** `TrainOnlyPreprocessor` fits sector codes, imputation medians, winsorization bounds, and OOD reference z-score statistics strictly on training partitions only.
- **Independent Subscores Preserved:** Rule-based Technical Score (`0–100`) and Fundamental Score (`0–100`) are computed separately and returned alongside ML outputs for explainability.

---

## 2. Verified Untouched Chronological Test Results (Common Eligible Clean Cohort)

- **Common Clean Cohort:** `105,000` observations across `97` KSE-100 tickers (`2016-08-09` to `2026-10-01`)
- **Purged Splits:** Train `62,670` (`2016-08-09`–`2024-10-18`), Val `18,233` (`2024-11-25`–`2025-09-22`), Test `19,630` (`2025-10-28`–`2026-10-01`)
- **Random Seed:** `42`

| Experiment | Test Samples | Macro F1 | Accuracy | Log Loss | Brier | ECE | MAE (%) | RMSE (%) | R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Technical-only** (`exp_a_technical_v101`) | 19,630 | 0.3067 | 0.3690 | 1.0998 | 0.6679 | 0.0789 | 8.8594 | 12.3364 | -0.0350 |
| **Fundamental-only** (`exp_b_fundamental_v101`) | 19,630 | 0.2440 | 0.3522 | 1.0952 | 0.6648 | 0.0353 | 8.8188 | 12.2316 | -0.0175 |
| **Combined** (`exp_c_combined_v101`) | 19,630 | 0.2966 | 0.3619 | 1.1101 | 0.6749 | 0.0764 | 9.0660 | 12.4489 | -0.0540 |
| *Baseline: Historical Frequency* | 19,630 | 0.1698 | 0.3417 | 1.0932 | 0.6632 | — | — | — | — |
| *Baseline: 20D Momentum Classifier* | 19,630 | 0.3318 | 0.3330 | 1.0939 | 0.6636 | — | — | — | — |
| *Baseline: Zero-Return Regressor* | 19,630 | — | — | — | — | — | 8.4992 | 12.1284 | -0.0004 |
| *Baseline: Historical Mean Regressor* | 19,630 | — | — | — | — | — | 8.7264 | 12.2052 | -0.0131 |

> **Honest Ablation Finding:** On the identical untouched `2025-10-28` to `2026-10-01` test cohort, **Combined (`exp_c_combined_v101`) did NOT outperform Technical-Only (`exp_a_technical_v101`)** on Macro F1 (`0.2966` vs `0.3067`), Accuracy (`0.3619` vs `0.3690`), Log Loss (`1.1101` vs `1.0998`), MAE (`9.0660%` vs `8.8594%`), or RMSE (`12.4489%` vs `12.3364%`). Furthermore, none of the three XGBoost regressors beat the simple Zero-Return baseline (`RMSE 12.1284%`, `MAE 8.4992%`) on this test window. See `artifacts/reports/module1_v101_report.md` and `artifacts/metrics/module1_v101_evaluation_summary.json` for full 4-fold walk-forward, calibration, SHAP, and provisional backtest diagnostics.

---

## 3. Standalone Prediction Interface & FastAPI Endpoints

### Python Interface
```python
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path("module 1 technical and fundamental").resolve()))
from models.predict import predict_stock

res = predict_stock("OGDC", as_of_timestamp="2026-06-15", model_version="exp_c_combined_v101")
print(json.dumps(res, indent=2))
```

### Standalone FastAPI Service
```bash
python -m uvicorn api.app:app --app-dir "module 1 technical and fundamental" --port 8011
```

Available endpoints:
- `GET /api/module1/health` — Module health, data version (`v1.0.1`), and saved model readiness.
- `GET /api/module1/predict/{ticker}?as_of=YYYY-MM-DD&model_version=exp_c_combined_v101` — Calibrated forecast, confidence category, independent subscores, SHAP summary, and safety warnings.
- `GET /api/module1/explain/{ticker}?as_of=YYYY-MM-DD&model_version=exp_c_combined_v101` — Dedicated exact TreeSHAP breakdown (Technical vs Fundamental vs Market Context).
- `GET /api/module1/models` — List of saved versioned model bundles under `artifacts/models/`.
- `GET /api/module1/evaluation` — Complete evaluation, baseline, walk-forward, sensitivity, SHAP, and provisional backtest JSON report.

---

## 4. Exact Reproduction Commands

```bash
# 1. Re-run all Module 1 experiments end-to-end (seed=42, read-only Module 0 v1.0.1)
python "module 1 technical and fundamental/run_experiments.py"

# 2. Run the complete automated test suite (legacy + 20-point v1.0.1 suite)
python -m pytest "module 1 technical and fundamental/tests" -v
```
