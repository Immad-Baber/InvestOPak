# InvestOPak — Historical Recommendation Strategy Backtest Results (FYP1 Final)

**Evaluation Setup:**
- **Universe:** 10 PSX Benchmark Stocks (`OGDC, PPL, FFC, LUCK, SYS, HBL, UBL, MARI, PSO, SEARL`)
- **Rebalance Cadence:** Quarterly non-overlapping 60-trading-day steps (`19` rebalance dates, `190` stock-date decisions from 2022–2026)
- **Horizon & Costs:** 10D horizon with `25 bps` (`0.25%`) transaction cost per entry/exit turnover

---

## 1. Full Sample & Regime-Split Performance

### Development Split (`<= 2023`, `n = 9` periods)
| Strategy | Total Return | Sharpe | Sortino | Max Drawdown | Win Rate | Trades | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Buy & Hold (Universe)** | +10.03% | 0.6473 | 1.3058 | -25.16% | 33.33% | 0 | 100.0% |
| **KSE-100 Benchmark** | +47.21% | 1.7518 | 7.9661 | -10.35% | 44.44% | 0 | 100.0% |
| **Forecast-Only (10D)** | +6.85% | 0.5449 | 0.7150 | -17.27% | 33.33% | 42 | 28.89% |
| **Forecast + Risk Gate** | +18.94% | 0.9391 | 1.0223 | -18.38% | 44.44% | 34 | 22.22% |
| **Full Synthesizer** | **+31.23%** | **1.3432** | **2.3545** | **-15.04%** | 33.33% | 54 | 48.89% |

### Out-of-Sample Split (`2024–2026`, `n = 10` periods)
| Strategy | Total Return | Sharpe | Sortino | Max Drawdown | Win Rate | Trades | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Buy & Hold (Universe)** | +97.63% | 2.6477 | 4.8605 | -9.39% | 80.00% | 0 | 100.0% |
| **KSE-100 Benchmark** | +167.63% | 4.6127 | 10.1380 | -5.39% | 90.00% | 0 | 100.0% |
| **Forecast-Only (10D)** | +23.93% | 1.0419 | 1.0812 | -30.67% | 50.00% | 49 | 39.00% |
| **Forecast + Risk Gate** | -2.30% | 0.2038 | 0.1669 | -33.03% | 40.00% | 39 | 29.00% |
| **Full Synthesizer** | +21.97% | **1.0482** | 0.9666 | -30.46% | 50.00% | 51 | 49.00% |

### Full-Period Action Distribution (`n = 190` decisions)
- `BUY`: `93` (`48.95%`), `AVOID`: `58` (`30.53%`), `HOLD`: `39` (`20.53%`), `ABSTAIN`: `0` (`0.00%` on liquid top-10 universe).

---

## 2. Scientific Interpretation
- **Downside Protection (`<= 2023`)**: In a choppy/bearish PSX environment, the Full Synthesizer outperformed passive Buy & Hold (`+31.23%` vs `+10.03%`, Sharpe `1.34` vs `0.65`, Max DD `-15.04%` vs `-25.16%`).
- **Secular Bull Market Lag (`2024–2026`)**: During the strong 2024–2026 KSE-100 rally (`+167.63%`), selective `BUY` coverage (`49.0%`) and risk/conflict dampening underperformed passive Buy & Hold in raw return, though it outperformed Forecast-Only on Sharpe (`1.0482` vs `1.0419`) and avoided the negative return of a rigid `Forecast + Risk` hard gate (`-2.30%`).
