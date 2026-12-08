# Recommendation Synthesizer OOS Backtest (Jan 2025 – Oct 2026)

- **Protocol:** Frozen `candidate_5d_t.joblib` & `candidate_10d_t.joblib` (trained `<= 2023-12-31`, calibrated `2024`), non-overlapping 10-trading-day rebalance dates (`45` dates, `4292` stock-decisions across `100` PSX equities).

## Overall 2025–2026 Results
| Action | Count | Share (%) | Mean 10D Return (%) | Median 10D Return (%) | Directional Win Rate (%) | Strict ±2.5% Band Hit (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BUY** | 636 | 14.82% | +1.327% | +0.738% | 55.03% | 38.99% |
| **WAIT** | 2761 | 64.33% | +0.639% | -0.048% | 39.12% (flat) | 39.12% |
| **AVOID** | 895 | 20.85% | -0.605% | -1.442% | 60.11% | 41.34% |
| ABSTAIN | 0 | 0.00% | — | — | — | — |
| *All OOS (Baseline)* | 4292 | 100.00% | +0.481% | — | 48.16% (>0%) | — |

## Yearly Breakdown (2025 vs 2026)
### 2025
| Action | Count | Mean 10D Return (%) | Directional Win Rate (%) |
| :--- | ---: | ---: | ---: |
| BUY | 339 | +1.233% | 55.16% |
| WAIT | 1501 | +1.694% | 38.04% |
| AVOID | 591 | +0.559% | 54.15% |
| ABSTAIN | 0 | — | — |

### 2026 (Jan–Oct)
| Action | Count | Mean 10D Return (%) | Directional Win Rate (%) |
| :--- | ---: | ---: | ---: |
| BUY | 297 | +1.436% | 54.88% |
| WAIT | 1260 | -0.618% | 40.4% |
| AVOID | 304 | -2.869% | 71.71% |
| ABSTAIN | 0 | — | — |
