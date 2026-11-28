# InvestOPak — HMM Statistical Comparison & Configuration Audit (FYP1 Final)

**Evaluation Set:** `2025–2026` (`n = 41,206` identical observations across A/B/C/D)

## 1. Configuration Reconciliation
- **Production HMM (`InvestOPak/backend/regime.py`)**: 5-seed (`[42..46]`), 3-state diagonal Gaussian HMM on z-scored `(mom10, mom20)` normalized by 250D volatility, using forward-backward smoothing on `df <= asof`.
- **Research Experiment (`scratch/exp_hmm_controlled_comparison.py`)**: 1-seed (`42`), 3-state diagonal Gaussian HMM (`n_iter=12`, `tol=1e-2`, `min_covar=1e-3`) fitted strictly on years `< Y` with **causal forward-only filtering** `P(S_t | x_{1:t})`.

## 2. Date-Block Bootstrap Results (`n = 1,000` blocks)
| Model | Acc | 95% Date-Block CI | Bal Acc | Macro F1 | Log Loss | ECE |
|---|---:|---|---:|---:|---:|---:|
| **A: Tech + News** | 0.4238 | [0.4083, 0.4398] | 0.4245 | 0.4227 | 1.0772 | 0.0400 |
| **B: Tech + News + Momentum Proxy** | 0.4203 | [0.4051, 0.4372] | 0.4216 | 0.4180 | 1.0762 | 0.0436 |
| **C: Causal HMM Hard States** | **0.4273** | [0.4120, 0.4437] | **0.4287** | **0.4259** | 1.0736 | 0.0350 |
| **D: Causal HMM Filtered Probs** | 0.4232 | [0.4082, 0.4380] | 0.4225 | 0.4224 | **1.0724** | **0.0341** |

- **Interpretation**: Overlapping 95% CIs indicate the `+0.70%` accuracy gain of `C` over `B` is modest in directional accuracy, while `D` provides the best probability quality (lowest Log Loss `1.0724`, lowest ECE `0.0341`).
- **Rule Respected**: Momentum-proxy inputs in `candidate_10d_tnh.joblib` are **not** replaced with HMM outputs without retraining.
