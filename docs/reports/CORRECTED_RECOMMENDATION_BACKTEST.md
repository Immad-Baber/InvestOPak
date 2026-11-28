# InvestOPak — Corrected Recommendation Backtest & Limitations (FYP1 Final)

**Backtest Scope:** `19` quarterly non-overlapping 60D steps (`190` stock-date decisions, `25 bps` transaction cost, 10 PSX benchmark stocks).

## 1. Results Summary
- **Dev (`<= 2023`, `n = 9`)**: Full Synthesizer `+31.23%` (Sharpe `1.3432`, MaxDD `-15.04%`) vs. Universe Buy & Hold `+10.03%` (Sharpe `0.6473`, MaxDD `-25.16%`).
- **OOS (`2024–2026`, `n = 10`)**: Full Synthesizer `+21.97%` (Sharpe `1.0482`, `49.0%` `BUY` coverage) vs. Universe Buy & Hold `+97.63%` (Sharpe `2.6477`) and KSE-100 `+167.63%`.

## 2. Disclosed Limitations
1. The backtest called `get_forecasting_lab_analysis` (which uses the frozen checkpoints trained through 2024), so `2022–2024` decisions are **in-sample** with respect to model training, while `2025–2026` is post-training.
2. During the 2024–2026 secular PSX bull run, the synthesizer's selective `BUY` coverage (`49%`) and risk/conflict dampening **underperformed** passive Buy & Hold in raw return.
