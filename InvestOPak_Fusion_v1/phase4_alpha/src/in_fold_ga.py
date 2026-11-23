"""Genuine In-Fold Genetic Algorithm Indicator Parameter Optimizer.

Implements online parameter optimization for conventional technical indicators:
- Search space: RSI period, MACD fast/slow/signal, Bollinger Band period/std, ATR period.
- Fitness function: Daily Cross-Sectional Spearman Rank IC against fwd_ret_20d strictly on training data.
- Generates optimized indicator features for test folds without lookahead.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats

from InvestOPak_Fusion_v1.src.ga_stream import _atr_pct, _bb_pctb, _macd_hist, _rsi

logger = logging.getLogger("phase4.in_fold_ga")


def evaluate_indicator_params(
    df_train: pd.DataFrame,
    params: Dict[str, Any],
    target_col: str = "fwd_ret_20d",
    eval_dates: Optional[np.ndarray] = None,
) -> float:
    """Compute indicator family on contiguous training sample and return mean daily cross-sectional IC."""
    # Compute on contiguous time series per ticker to preserve rolling indicator accuracy
    df = df_train.copy().sort_values(["effective_ticker", "trading_date"]).reset_index(drop=True)
    
    # Generate indicators per ticker
    out_sig = []
    for tk, grp in df.groupby("effective_ticker"):
        g = grp.copy().sort_values("trading_date").reset_index(drop=True)
        c = g["close"].astype(float)
        h = g["high"].astype(float)
        l = g["low"].astype(float)

        rsi = _rsi(c, int(params["rsi_period"]))
        macd = _macd_hist(c, int(params["macd_fast"]), int(params["macd_slow"]), int(params["macd_sig"]))
        bb = _bb_pctb(c, int(params["bb_period"]), float(params["bb_std"]))
        atr = _atr_pct(h, l, c, int(params["atr_period"]))
        
        sig = rsi + macd * 10.0 + bb * 50.0 - atr * 5.0
        g["sig"] = sig
        out_sig.append(g[["effective_ticker", "trading_date", "sig", target_col]])

    temp_df = pd.concat(out_sig, ignore_index=True).dropna()
    if eval_dates is not None:
        temp_df = temp_df[temp_df["trading_date"].isin(eval_dates)]

    daily_ics = []
    for dt, grp in temp_df.groupby("trading_date"):
        if len(grp) >= 10 and grp["sig"].std() > 1e-6 and grp[target_col].std() > 1e-6:
            r, _ = stats.spearmanr(grp["sig"], grp[target_col])
            if not np.isnan(r):
                daily_ics.append(r)

    return float(np.mean(daily_ics)) if daily_ics else 0.0


def optimize_indicator_parameters_in_fold(
    df_train: pd.DataFrame,
    n_generations: int = 5,
    pop_size: int = 15,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run genetic optimization on training fold to select optimal indicator parameters."""
    logger.info("Running In-Fold GA Parameter Optimization (Gens=%d, Pop=%d)...", n_generations, pop_size)
    rng = np.random.default_rng(seed)

    def _random_chromosome():
        fast = rng.integers(8, 16)
        slow = rng.integers(max(fast + 5, 20), 40)
        return {
            "rsi_period": int(rng.integers(7, 28)),
            "macd_fast": int(fast),
            "macd_slow": int(slow),
            "macd_sig": int(rng.integers(7, 14)),
            "bb_period": int(rng.integers(12, 30)),
            "bb_std": round(float(rng.uniform(1.6, 2.4)), 2),
            "atr_period": int(rng.integers(10, 25)),
        }

    population = [_random_chromosome() for _ in range(pop_size)]
    # Seed with standard default
    population[0] = {
        "rsi_period": 14,
        "macd_fast": 12,
        "macd_slow": 26,
        "macd_sig": 9,
        "bb_period": 20,
        "bb_std": 2.0,
        "atr_period": 14,
    }

    best_params = population[0]
    best_abs_ic = -1.0
    best_ic = 0.0

    # Sample dates for IC evaluation, but keep contiguous history for indicator computation
    all_dates = df_train["trading_date"].unique()
    sample_size = min(150, len(all_dates))
    eval_dates_sample = rng.choice(all_dates, size=sample_size, replace=False)

    for gen in range(n_generations):
        scores = []
        for chrom in population:
            ic = evaluate_indicator_params(df_train, chrom, eval_dates=eval_dates_sample)
            scores.append((chrom, ic))

        scores.sort(key=lambda x: abs(x[1]), reverse=True)
        top_chrom, top_ic = scores[0]

        if abs(top_ic) > best_abs_ic:
            best_params = top_chrom.copy()
            best_abs_ic = abs(top_ic)
            best_ic = top_ic

        logger.info("In-Fold GA Gen %d: Best Abs Daily IC = %.4f | Current Gen Top IC = %+.4f", gen + 1, best_abs_ic, top_ic)

        # Crossover & Mutate
        elites = [scores[i][0] for i in range(min(3, len(scores)))]
        new_pop = elites.copy()

        while len(new_pop) < pop_size:
            p1 = rng.choice(elites)
            p2 = rng.choice(elites)
            # Uniform crossover
            child = {k: (p1[k] if rng.random() < 0.5 else p2[k]) for k in p1}
            # Mutation
            if rng.random() < 0.3:
                child = _random_chromosome()
            new_pop.append(child)

        population = new_pop

    logger.info("In-Fold GA Optimization Complete: Best Params = %s (IC = %+.4f)", best_params, best_ic)
    return best_params


def generate_optimized_ga_features(df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
    """Generate technical features using the optimized parameter set."""
    out_dfs = []
    for tk, grp in df.groupby("effective_ticker"):
        g = grp.copy().sort_values("trading_date").reset_index(drop=True)
        c = g["close"].astype(float)
        h = g["high"].astype(float)
        l = g["low"].astype(float)

        g["ga_opt_rsi"] = _rsi(c, int(params["rsi_period"]))
        g["ga_opt_macd"] = _macd_hist(c, int(params["macd_fast"]), int(params["macd_slow"]), int(params["macd_sig"]))
        g["ga_opt_bb"] = _bb_pctb(c, int(params["bb_period"]), float(params["bb_std"]))
        g["ga_opt_atr"] = _atr_pct(h, l, c, int(params["atr_period"]))
        out_dfs.append(g)

    return pd.concat(out_dfs, ignore_index=True)[["effective_ticker", "trading_date", "ga_opt_rsi", "ga_opt_macd", "ga_opt_bb", "ga_opt_atr"]]
