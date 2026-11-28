# InvestOPak — 10D Performance Collapse Analysis (`purged_v2` vs `purged_v3`)

## 1. Observed Discrepancy
- `purged_v2` 10D (`107` features, `max_iter=120`): Accuracy `33.93%`, `T_oos = 10.0000` (optimizer upper bound).
- `purged_v3` 10D (`66` exact original features, `max_iter=200`): Accuracy **`41.29%`**, `T_oos = 1.8571`, LogLoss `1.0745`, ECE `0.0076`.

## 2. Root Cause
Adding `41` unallowlisted columns from `track_a_technical_panel.parquet` and `track_c_news_panel.parquet` in `purged_v2` introduced noisy/collinear features that overfit `<= 2023` training data, causing severe out-of-sample logit miscalibration on 2024 (`T_oos` hit `10.0`) and collapsing 2025–2026 accuracy to `33.93%`. Restoring the exact `66`-feature allowlist in `purged_v3` immediately restored `41.29%` accuracy and well-behaved `T_oos = 1.8571`.
