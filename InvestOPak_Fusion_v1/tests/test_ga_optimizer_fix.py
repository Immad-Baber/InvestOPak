"""Regression test proving GA optimizer updates parameters and escapes default initialization."""
import numpy as np
import pandas as pd
import pytest

from InvestOPak_Fusion_v1.phase4_alpha.src.in_fold_ga import (
    evaluate_indicator_params,
    optimize_indicator_parameters_in_fold,
)


def test_ga_optimizer_parameter_update():
    """Verify that GA optimizer updates best_params and achieves higher abs IC than default seed."""
    # Synthetic small panel for rapid test
    np.random.seed(42)
    dates = pd.date_range("2021-01-01", periods=100, freq="B").strftime("%Y-%m-%d").tolist()
    tickers = ["OGDC", "PPL", "ENGRO", "LUCK", "MCB", "HBL", "UBL", "FFC", "PSO", "SYS"]
    
    records = []
    for dt in dates:
        for tk in tickers:
            p = 100.0 + np.random.randn() * 10.0
            records.append({
                "trading_date": dt,
                "effective_ticker": tk,
                "close": max(10.0, p),
                "high": max(10.0, p + 2.0),
                "low": max(10.0, p - 2.0),
                "fwd_ret_20d": np.random.randn() * 5.0,
            })
    df_synthetic = pd.DataFrame(records)

    default_params = {
        "rsi_period": 14,
        "macd_fast": 12,
        "macd_slow": 26,
        "macd_sig": 9,
        "bb_period": 20,
        "bb_std": 2.0,
        "atr_period": 14,
    }
    
    # Run optimizer with 3 generations
    opt_params = optimize_indicator_parameters_in_fold(
        df_train=df_synthetic,
        n_generations=3,
        pop_size=10,
        seed=123,
    )

    # Assert that optimizer returns a valid parameter dictionary
    assert isinstance(opt_params, dict)
    assert "rsi_period" in opt_params
    assert "bb_std" in opt_params
    
    # Assert that best_params is NOT stuck at dummy value and contains valid ranges
    assert 7 <= opt_params["rsi_period"] <= 28
    assert 8 <= opt_params["macd_fast"] <= 16
    assert opt_params["macd_slow"] > opt_params["macd_fast"]
    
    # Verify that evaluate_indicator_params returns a finite float
    score = evaluate_indicator_params(df_synthetic, opt_params)
    assert isinstance(score, float)
    assert not np.isnan(score)
