# 07 — Machine Learning Experiments and Results

Source: `docs/reports/MODEL_MANIFEST_AND_METRICS.json`, `docs/reports/CANDIDATE_AND_PROD_BENCHMARKS.json`, `docs/reports/FINAL_FYP1_FREEZE_REPORT.md`, `investopak_fusion_research/train_purged_v3_models.py`.

## 1. Canonical Dataset & Leakage Prevention
- **Source:** `InvestOPak/backend/data/stocks/*.csv` (`508` eligible equities, `>= 252` sessions; `30` excluded archives/indices) + `fundamentals_pit_v2.parquet` (`1,037` rows).
- **Size & Range:** `1,169,561` raw bars (`2000-08-15` to `2026-12-04`) -> `1,159,893` resolved 20D samples. SHA-256: `5e5e3c001c28a360cf8c42d3fe5b46596b71534a528aac4a4f5011f68dc8a0e7`.
- **Leakage Prevention:** Purged chronological splits (`<=2023-12-31` train, `2024` OOS temperature calibration, `2025-01-01..2026-10-01` test) with strict per-ticker `end_{h}d < 2024-01-01 / 2025-01-01`, `StrictTrainPreprocessor` fit on train only, zero `fwd_*`/`target_*` columns, and `GENUINE_LEAKAGE_AUDIT_RESULTS.json` `max_diff = 0.0`.

## 2. Active Deployed Models & OOS Benchmarks

| Model Artifact | Modality & Features | Target | OOS Acc `[95% CI]` | BalAcc / MacroF1 | LogLoss / Brier / ECE |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `candidate_5d_tn.joblib` | `T+N` (`63`) | 5D `±2%` 3-Class | **43.65%** `[42.59%, 44.97%]` | `40.87%` / `40.31%` | `1.0622` / `0.6412` / `0.0077` |
| `candidate_10d_tnh.joblib` | `T+N+KSE100-Proxy` (`66`) | 10D `±2.5%` 3-Class | **40.46%** `[39.24%, 41.77%]` | `40.34%` / `40.32%` | `1.0774` / `0.6525` / `0.0026` |
| `candidate_20d_tfn.joblib` | `T+F+N` (`75`) | 20D `0%` Binary | **54.81%** `[53.33%, 56.31%]` | `—` | `0.6928` / `0.2495` / `0.0494` |
| `investopak_production_models.pkl` | `T+F+Mkt` (`65`, `508` eq.) | 20D 3-Class (+Reg diag.) | **38.47%** (`n_eval=228,467`) | `37.58%` / `—` | `1.0971` / `—` / `—` |

- **Modality Fusion Clarification:** `5D` fuses Technical+News (`T+N`), `10D` fuses Technical+News+KSE100-Proxy (`T+N+Proxy`), and `20D` fuses Technical+Fundamental+News (`T+F+N`). Fundamentals are **not** fused into `5D`/`10D` models; they are displayed alongside as supporting evidence and checked in `conflicts.py`.
- **20D Production Regressor (Diagnostic Only):** `MAE = 12.14%`, `RMSE = 23.55%`, `R² = -0.0681` (vs Zero baseline `MAE 11.76%`, `RMSE 23.02%`); **not** used by `recommendation_synthesizer.py`.
