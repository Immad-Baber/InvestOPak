# Genetic Algorithm indicator optimisation

The GA searches eight indicator families: RSI, MACD, EMA, Bollinger Bands, ADX, OBV, ATR and Stochastic. The genome includes indicator on/off bits plus constrained parameters (periods, thresholds and MACD/EMA ordering). Invalid genomes are repaired before evaluation.

## Evaluation design

1. Sort the available OHLCV history chronologically.
2. Reserve the last 30% as a final holdout. The optimiser never calls fitness on this segment.
3. Score candidates on up to three contiguous chronological validation folds inside the first 70%, using earlier rows only as indicator warm-up.
4. Fitness is median validation Sharpe minus drawdown and turnover penalties, with a low-exposure penalty. Candidates without sufficient trades receive a poor score.
5. Use deterministic seeded initialization, tournament selection, elitism, crossover and mutation.
6. After selecting a genome, evaluate it once on the final holdout and compare with fixed short/medium/long baselines and buy-and-hold.

The optimizer is long/flat, daily-close based, and charges `DEFAULT_COST` for each position change. This is a research baseline, not a broker-executable strategy. Survivorship bias, stale data, corporate actions, slippage, taxes, market impact, parameter search breadth and small holdouts can materially affect results. Prefer stability across multiple symbols and time periods over a single best score.

## Reproduce

```powershell
python -m backend.ga --ticker LUCK --pop 10 --generations 8 --seed 42
```

Results are written to `docs/ga_results/LUCK.json`. The checked-in report uses the local historical CSV; inspect its `split_date` before interpreting it. The supplied LUCK series ends in 2015, so it is not current-market evidence.
