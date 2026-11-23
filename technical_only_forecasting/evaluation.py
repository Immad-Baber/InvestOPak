"""Phase 7: Comprehensive Model & Financial Evaluation Metrics."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

import config as cfg

logger = logging.getLogger("technical_forecasting.evaluation")


def compute_classification_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray
) -> Dict[str, Any]:
    """Compute complete classification metrics suite."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.argmax(y_probs, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    # Per-class metrics
    per_class_p = precision_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0).tolist()
    per_class_r = recall_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0).tolist()
    per_class_f1 = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0).tolist()

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    ll = float(log_loss(y_true, y_probs, labels=[0, 1, 2]))

    # Brier score (multi-class mean squared probability error)
    y_one_hot = np.eye(3)[y_true]
    brier = float(np.mean(np.sum((y_probs - y_one_hot) ** 2, axis=1)))

    return {
        "samples": len(y_true),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": {
            "bearish_0": {"precision": round(per_class_p[0], 4), "recall": round(per_class_r[0], 4), "f1": round(per_class_f1[0], 4)},
            "sideways_1": {"precision": round(per_class_p[1], 4), "recall": round(per_class_r[1], 4), "f1": round(per_class_f1[1], 4)},
            "bullish_2": {"precision": round(per_class_p[2], 4), "recall": round(per_class_r[2], 4), "f1": round(per_class_f1[2], 4)},
        },
        "confusion_matrix": cm,
        "log_loss": round(ll, 4),
        "brier_score": round(brier, 4),
    }


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, Any]:
    """Compute regression metrics: MAE, RMSE, R2, and directional agreement."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))

    # Directional agreement (% where sign of prediction matches sign of actual return)
    valid_nonzero = (y_true != 0.0) & (y_pred != 0.0)
    if valid_nonzero.sum() > 0:
        dir_agree = float(np.mean(np.sign(y_true[valid_nonzero]) == np.sign(y_pred[valid_nonzero])) * 100.0)
    else:
        dir_agree = 0.0

    return {
        "samples": len(y_true),
        "mae_pct": round(mae, 4),
        "rmse_pct": round(rmse, 4),
        "r2_score": round(r2, 4),
        "directional_agreement_pct": round(dir_agree, 2),
    }


def simulate_trading_strategy(
    df_eval: pd.DataFrame,
    y_probs: np.ndarray,
    actual_returns_col: str = "target_ret_20d_pct",
    cost_bps: float = 15.0,
    slippage_bps: float = 5.0
) -> Dict[str, Any]:
    """Simulate a realistic trading strategy driven by model class probabilities.
    
    Trading Rules:
    - Long signal: P(Bullish) > 0.40 and P(Bullish) == max(p)
    - Short/Flat signal: P(Bearish) > 0.40 and P(Bearish) == max(p)
    - Else: Cash / Neutral (0% return)
    - Holding period: 20 trading sessions.
    - Transaction cost: 15 bps commission/tax + 5 bps slippage per side (40 bps round-trip).
    """
    total_cost_pct = (cost_bps + slippage_bps) * 2.0 / 10000.0 * 100.0  # 0.40% round-trip

    p_bear = y_probs[:, 0]
    p_side = y_probs[:, 1]
    p_bull = y_probs[:, 2]

    actual_ret = df_eval[actual_returns_col].to_numpy()

    # Generate signals
    signals = np.zeros(len(df_eval))
    is_long = (p_bull > 0.40) & (p_bull > p_bear) & (p_bull > p_side)
    is_short = (p_bear > 0.40) & (p_bear > p_bull) & (p_bear > p_side)

    signals[is_long] = 1.0
    signals[is_short] = -1.0  # In practice, long/flat or market-neutral short

    # Net returns after transaction cost
    trade_returns = signals * actual_ret - np.where(signals != 0, total_cost_pct, 0.0)

    # Active trades
    active_mask = signals != 0
    active_trades = int(active_mask.sum())

    if active_trades > 0:
        win_trades = int((trade_returns[active_mask] > 0).sum())
        win_rate = float(win_trades / active_trades * 100.0)
        mean_trade_ret = float(np.mean(trade_returns[active_mask]))
        std_trade_ret = float(np.std(trade_returns[active_mask]))
        # Annualized Sharpe (assuming ~12 20-session non-overlapping equivalents per year)
        sharpe = float((mean_trade_ret / max(std_trade_ret, 1e-6)) * np.sqrt(12.0))
    else:
        win_rate = 0.0
        mean_trade_ret = 0.0
        std_trade_ret = 0.0
        sharpe = 0.0

    # Approximate max drawdown on cumulative trade return series
    cum_returns = np.cumsum(trade_returns)
    running_max = np.maximum.accumulate(cum_returns)
    drawdowns = running_max - cum_returns
    max_drawdown = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

    turnover = float(active_trades / max(len(df_eval), 1) * 100.0)

    return {
        "total_eval_samples": len(df_eval),
        "active_trades": active_trades,
        "turnover_pct": round(turnover, 2),
        "win_rate_pct": round(win_rate, 2),
        "mean_trade_return_pct": round(mean_trade_ret, 2),
        "sharpe_ratio": round(sharpe, 2),
        "max_drawdown_pct": round(max_drawdown, 2),
        "total_round_trip_cost_pct": round(total_cost_pct, 2),
    }
