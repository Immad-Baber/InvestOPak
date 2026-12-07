# InvestOPak — Validation & Experiment Results (`2026-12-06`)

All experimental results, charts, and reproducible scripts from the December 6, 2026 validation suite are archived here.

## Results JSON Files

| File | Description |
|---|---|
| `exp_final_multimodal_v2_results.json` | Controlled multimodal ablation (`5D`, `10D`, `20D`) using `track_c_news_panel_v2.parquet`, quiet OOS, PIT liquid universe, and post-`2026-10-01` slice. |
| `exp_targeted_news_validation_results.json` | Isolated news-group ablations (`market`, `sector`, `company`, `sentiment-only`, `coverage/intensity`, `events`, `Cal`-selected reduced `8`) + 1,000-replicate date-block bootstraps. |
| `exp_walkforward_fusion_results.json` | 3-fold expanding-window walk-forward (`2024`, `2025`, `2026`) across `E01`–`E13` + `RN4`, `Cal`-matched selective prediction, and date-block bootstraps. |
| `exp_focused_rolling_sector_results.json` | Rolling `2Y`/`3Y` training-window comparison and quantitative sector-context (`SEC_10`) evaluation across `2024–2026`. |
| `exp_historical_and_repro_results.json` | 21-fold Technical-only benchmark (`2006–2026`), missing fusion configs (`T+N+S`, `T+N+F+S`, `RedTech+N` two-stage), and exact post-`2026-10-01` diagnostic reproduction. |
| `exp_comprehensive_final_results.json` | Consolidated 21-fold + missing fusion + Oct–Nov run output. |
| `exp_monthly_2026_results.json` | Month-by-month expanding-window retraining (`2026-01` .. `2026-10`) for `T` and `T+F` across `5D`, `10D`, `20D` + selective prediction. |
| `exp_frozen_2026_monthly_diag_results.json` | Frozen `<=2023`-trained / `2024`-calibrated month-by-month 2026 diagnostic (`5D` & `10D`) + exact post-`2026-10-01` reproduction. |
| `exp_final_selective_comparison_results.json` | Head-to-head `Cal`-frozen selective prediction (`100%`, `75%`, `50%`, `30%`, `20%`, `10%`) across `Frozen 2023`, `Annual 2024`, and `Monthly 2026` (`T` & `T+F`, pooled + monthly). |

## Charts (`charts/`)
- `charts/annual_accuracy_trends.png` — 21-fold expanding walk-forward accuracy (`2006–2026`) across `5D`, `10D`, `20D`.
- `charts/accuracy_vs_coverage.png` — Accuracy vs. prediction coverage (`10%–100%`) across `5D`, `10D`, `20D`.

## Scripts (`scripts/`)
All 22 Python scripts used to run the audits, ablations, walk-forward validations, monthly evaluations, selective comparisons, chart generation, and `candidate_5d_t.joblib` / `candidate_10d_t.joblib` serialization.
