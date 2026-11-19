# InvestOPak / PSXpert — `independent_forecasting_v2`

Isolated versioned research phase (`v2.0.0-independent`) for historical data remediation, multi-regime training, and independent forecasting model optimization across three strictly separated tracks:

- **Track A — Technical-Only** (`2007–2026` multi-year, multi-regime expanding & rolling-window evaluation)
- **Track B — Fundamental-Only** (Accounting-only vs Valuation, staleness `90d/180d/270d/365d`, horizons `20d/60d/120d`, accounting-identity equity recovery + 368-PDF audit)
- **Track C — News-Only** (Module 2 FinBERT audit, honest human-evaluation status, horizons `1d/5d/10d/20d`, company vs market news)

> **Critical Policy:** No combined Technical + Fundamental + News + HMM forecasting model is trained or deployed in this phase. All upstream Module 0 `v1.0.1`, Module 1 `v1.0.1`, `combined_v2`, `combined_v3`, Module 2, backend, and raw datasets remain strictly untouched.

## Reproduction Commands

```powershell
# Run all 10 stages end-to-end (seed=42)
python "PSX-prototype-\independent_forecasting_v2\run_all.py"

# Run automated Part 14 verification suite
python -m pytest "PSX-prototype-\independent_forecasting_v2\tests" -v
```
