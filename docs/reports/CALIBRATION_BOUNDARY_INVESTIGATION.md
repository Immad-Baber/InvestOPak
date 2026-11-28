# InvestOPak — Calibration Boundary Investigation (`T_oos = 10.0` in `purged_v2` vs `purged_v3`)

## 1. Optimizer Configuration
`fit_temperature` minimizes negative log-likelihood (`log_loss`) on the purged 2024 calibration split using `L-BFGS-B` with bounds `[(0.1, 10.0)]`.

## 2. Why `purged_v2` Hit `T_oos = 10.0`
In `purged_v2`, the 107-feature `10d_proxy` and 104-feature `20d` models were severely overconfident on the 2024 calibration split (uncalibrated ECE `0.2900` on 10D, `0.2653` on 20D), pushing `L-BFGS-B` to the `10.0` upper bound to flatten probabilities toward uniform.

## 3. Resolution in `purged_v3`
With the exact `63 / 66 / 75` feature allowlists in `purged_v3`, all three temperatures converged cleanly inside `(0.1, 10.0)`:
- **5D**: `T_oos = 1.5468` (`ECE = 0.0029`)
- **10D**: `T_oos = 1.8571` (`ECE = 0.0076`)
- **20D**: `T_oos = 1.5427` (`ECE = 0.0452`)
