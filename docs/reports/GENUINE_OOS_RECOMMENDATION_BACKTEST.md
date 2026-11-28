# InvestOPak — Genuine Out-of-Sample Recommendation Backtest (2025–2026)

**Model Used:** `candidate_10d_tnh_proxy_purged_v3.joblib` (trained `<= 2023-12-31`, calibrated `2024` — **100% genuine OOS on 2025–2026**).  
**Setup:** `435` trading days (`2025-01-01` to `2026-10-01`), `44` non-overlapping 10D rebalances, `440` decisions, T+1 execution, idle cash, daily marked-to-market drawdown.

| Strategy | Total Return | Ann. Return | Sharpe | Sortino | Max Drawdown | Avg Exposure | Trades |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Buy & Hold (10-Stock Universe)** | +1.87% | +1.08% | 0.1908 | 0.1864 | -26.81% | 100.0% | 0 |
| **KSE-100 Benchmark** | +44.12% | +23.58% | 0.9701 | 1.0148 | -22.57% | 100.0% | 0 |
| **Forecast-Only** | +12.54% | +7.08% | 0.4527 | 0.3648 | -13.06% | 26.71% | 151 |
| **Forecast + Risk Gate** | +9.80% | +5.56% | 0.5160 | 0.3579 | **-8.32%** | 16.14% | 97 |
| **Full Corrected Synthesizer** | **+13.19%** | **+7.44%** | **0.5506** | **0.3800** | -10.91% | 18.02% | 111 |

**Action Distribution (`n = 440`):** `WAIT: 295`, `BUY: 79`, `AVOID: 66`.  
**Conclusion:** On genuine 2025–2026 OOS data, the Full Corrected Synthesizer outperformed both Universe Buy & Hold (`+13.19%` vs `+1.87%`, Sharpe `0.5506` vs `0.1908`) and Forecast-Only (`+13.19%` vs `+12.54%`), while lagging the KSE-100 index (`+44.12%`).
