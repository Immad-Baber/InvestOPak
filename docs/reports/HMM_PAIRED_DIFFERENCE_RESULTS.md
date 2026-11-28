# InvestOPak — HMM Paired Difference Results (FYP1 Final)

**Evaluation Set:** `2025–2026` (`n = 41,206` identical observations)

| Comparison | Observed Acc Diff | Interpretation |
|---|---:|---|
| **C (Causal HMM Hard) vs A (Tech+News)** | `+0.35%` (`0.4273 - 0.4238`) | Modest gain; 95% CIs overlap (`[0.4120, 0.4437]` vs `[0.4083, 0.4398]`) |
| **C (Causal HMM Hard) vs B (Momentum Proxy)** | `+0.70%` (`0.4273 - 0.4203`) | Consistent improvement in accuracy, BalAcc (`+0.71%`), MacroF1 (`+0.79%`), and ECE (`-0.0086`) |
| **D (Causal HMM Probs) vs A (Tech+News)** | `-0.06%` (`0.4232 - 0.4238`) | Statistically indistinguishable accuracy, but lower LogLoss (`1.0724` vs `1.0772`) and ECE (`0.0341` vs `0.0400`) |
| **D (Causal HMM Probs) vs B (Momentum Proxy)** | `+0.29%` (`0.4232 - 0.4203`) | Lower LogLoss (`-0.0038`) and ECE (`-0.0095`) |
| **C vs D** | `+0.41%` (`0.4273 - 0.4232`) | Hard states slightly higher accuracy; filtered probs slightly better LogLoss/ECE |

**Conclusion:** Causal HMM does **not** show statistically significant accuracy superiority over `A` or `B` at 95% confidence, but `D` (Causal HMM Filtered Probs) provides the best probability calibration quality (`LogLoss 1.0724`, `ECE 0.0341`).
