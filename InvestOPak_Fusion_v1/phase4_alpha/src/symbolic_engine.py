"""Vectorized Symbolic Expression Engine for Alpha Discovery.

Implements an Abstract Syntax Tree (AST) for symbolic financial formulas:
- Terminals: OHLCV price/volume series and technical indicator factors.
- Time-series operators: Ts_Delta, Ts_Mean, Ts_Std, Ts_Min, Ts_Max, Ts_Rank.
- Cross-sectional operators: Cs_Rank.
- Arithmetic operators: Add, Sub, Mul, ProtectedDiv.
- Bounded depth, complexity penalties, and NaN-safe execution.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger("phase4.symbolic")

# Available terminal variable features in dataset
TERMINAL_FEATURES = [
    "close",
    "volume",
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "vol_20d",
    "vol_ratio_20d",
    "dist_sma_20",
    "dist_sma_50",
    "dist_sma_200",
    "rel_ret_20d_vs_kse100",
    "rolling_beta_60d",
    "cs_rank_ret_20d",
    "cs_rank_volume",
    "cs_rank_volatility",
]


# =====================================================================
# Vectorized Primitives
# =====================================================================
def op_add(x: pd.Series, y: pd.Series, df: pd.DataFrame) -> pd.Series:
    return x + y


def op_sub(x: pd.Series, y: pd.Series, df: pd.DataFrame) -> pd.Series:
    return x - y


def op_mul(x: pd.Series, y: pd.Series, df: pd.DataFrame) -> pd.Series:
    res = x * y
    return res.clip(-1e6, 1e6)


def op_protected_div(x: pd.Series, y: pd.Series, df: pd.DataFrame) -> pd.Series:
    denom = y.replace(0, np.nan)
    res = x / denom
    return res.replace([np.inf, -np.inf], np.nan).clip(-100.0, 100.0)


def op_ts_delta(x: pd.Series, d: int, df: pd.DataFrame) -> pd.Series:
    s = df.groupby("effective_ticker", group_keys=False)[x.name if hasattr(x, "name") and x.name in df.columns else None].diff(d) if hasattr(x, "name") and x.name in df.columns else x.groupby(df["effective_ticker"]).diff(d)
    return s


def op_ts_mean(x: pd.Series, d: int, df: pd.DataFrame) -> pd.Series:
    return x.groupby(df["effective_ticker"]).rolling(d, min_periods=max(2, d // 2)).mean().reset_index(level=0, drop=True)


def op_ts_std(x: pd.Series, d: int, df: pd.DataFrame) -> pd.Series:
    return x.groupby(df["effective_ticker"]).rolling(d, min_periods=max(2, d // 2)).std().reset_index(level=0, drop=True)


def op_ts_min(x: pd.Series, d: int, df: pd.DataFrame) -> pd.Series:
    return x.groupby(df["effective_ticker"]).rolling(d, min_periods=max(2, d // 2)).min().reset_index(level=0, drop=True)


def op_ts_max(x: pd.Series, d: int, df: pd.DataFrame) -> pd.Series:
    return x.groupby(df["effective_ticker"]).rolling(d, min_periods=max(2, d // 2)).max().reset_index(level=0, drop=True)


def op_ts_rank(x: pd.Series, d: int, df: pd.DataFrame) -> pd.Series:
    """Rolling percentile rank over past d sessions."""
    def _pct_rank(w):
        return (w[-1] > w).sum() / (len(w) - 1.0) if len(w) > 1 else 0.5

    return x.groupby(df["effective_ticker"]).rolling(d, min_periods=max(3, d // 2)).apply(_pct_rank, raw=True).reset_index(level=0, drop=True)


def op_cs_rank(x: pd.Series, df: pd.DataFrame) -> pd.Series:
    """Cross-sectional percentile rank across active tickers on that date."""
    return x.groupby(df["trading_date"]).rank(pct=True)


# =====================================================================
# AST Nodes
# =====================================================================
class Node:
    """Base AST Node."""

    def evaluate(self, df: pd.DataFrame) -> pd.Series:
        raise NotImplementedError

    def to_formula(self) -> str:
        raise NotImplementedError

    def depth(self) -> int:
        raise NotImplementedError

    def node_count(self) -> int:
        raise NotImplementedError


class VariableNode(Node):
    def __init__(self, name: str):
        self.name = name

    def evaluate(self, df: pd.DataFrame) -> pd.Series:
        if self.name not in df.columns:
            return pd.Series(0.0, index=df.index)
        return pd.to_numeric(df[self.name], errors="coerce")

    def to_formula(self) -> str:
        return self.name

    def depth(self) -> int:
        return 1

    def node_count(self) -> int:
        return 1


class ConstantNode(Node):
    def __init__(self, value: float):
        self.value = float(value)

    def evaluate(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(self.value, index=df.index)

    def to_formula(self) -> str:
        return f"{self.value:.2f}"

    def depth(self) -> int:
        return 1

    def node_count(self) -> int:
        return 1


class UnaryOpNode(Node):
    def __init__(self, op_name: str, child: Node, param: Optional[int] = None):
        self.op_name = op_name
        self.child = child
        self.param = param

    def evaluate(self, df: pd.DataFrame) -> pd.Series:
        c_val = self.child.evaluate(df)
        if self.op_name == "Cs_Rank":
            return op_cs_rank(c_val, df)
        elif self.op_name == "Ts_Delta":
            d = self.param if self.param else 5
            return op_ts_delta(c_val, d, df)
        elif self.op_name == "Ts_Mean":
            d = self.param if self.param else 10
            return op_ts_mean(c_val, d, df)
        elif self.op_name == "Ts_Std":
            d = self.param if self.param else 10
            return op_ts_std(c_val, d, df)
        elif self.op_name == "Ts_Min":
            d = self.param if self.param else 10
            return op_ts_min(c_val, d, df)
        elif self.op_name == "Ts_Max":
            d = self.param if self.param else 10
            return op_ts_max(c_val, d, df)
        elif self.op_name == "Ts_Rank":
            d = self.param if self.param else 10
            return op_ts_rank(c_val, d, df)
        elif self.op_name == "Sign":
            return np.sign(c_val)
        elif self.op_name == "Abs":
            return np.abs(c_val)
        elif self.op_name == "Log":
            return np.log1p(np.abs(c_val))
        return c_val

    def to_formula(self) -> str:
        if self.param is not None:
            return f"{self.op_name}({self.child.to_formula()}, {self.param})"
        return f"{self.op_name}({self.child.to_formula()})"

    def depth(self) -> int:
        return 1 + self.child.depth()

    def node_count(self) -> int:
        return 1 + self.child.node_count()


class BinaryOpNode(Node):
    def __init__(self, op_name: str, left: Node, right: Node):
        self.op_name = op_name
        self.left = left
        self.right = right

    def evaluate(self, df: pd.DataFrame) -> pd.Series:
        l_val = self.left.evaluate(df)
        r_val = self.right.evaluate(df)
        if self.op_name == "Add":
            return op_add(l_val, r_val, df)
        elif self.op_name == "Sub":
            return op_sub(l_val, r_val, df)
        elif self.op_name == "Mul":
            return op_mul(l_val, r_val, df)
        elif self.op_name == "ProtectedDiv":
            return op_protected_div(l_val, r_val, df)
        return l_val

    def to_formula(self) -> str:
        return f"{self.op_name}({self.left.to_formula()}, {self.right.to_formula()})"

    def depth(self) -> int:
        return 1 + max(self.left.depth(), self.right.depth())

    def node_count(self) -> int:
        return 1 + self.left.node_count() + self.right.node_count()


# =====================================================================
# Factor Evaluator (Daily Cross-Sectional IC strictly within Train Window)
# =====================================================================
def evaluate_factor_fitness(
    factor_node: Node,
    df_train: pd.DataFrame,
    target_col: str = "fwd_ret_20d",
    max_depth: int = 4,
    min_coverage_pct: float = 85.0,
) -> Dict[str, Any]:
    """Compute daily cross-sectional Spearman Rank IC strictly on training window."""
    depth = factor_node.depth()
    n_nodes = factor_node.node_count()

    # Complexity constraints
    if depth > max_depth or n_nodes > 10:
        return {"fitness": -999.0, "mean_daily_ic": 0.0, "coverage_pct": 0.0, "valid": False}

    try:
        factor_values = factor_node.evaluate(df_train)
    except Exception as e:
        return {"fitness": -999.0, "mean_daily_ic": 0.0, "coverage_pct": 0.0, "valid": False}

    valid_mask = factor_values.notna() & df_train[target_col].notna() & ~np.isinf(factor_values)
    cov_pct = (valid_mask.sum() / len(df_train)) * 100.0

    if cov_pct < min_coverage_pct:
        return {"fitness": -999.0, "mean_daily_ic": 0.0, "coverage_pct": cov_pct, "valid": False}

    eval_df = pd.DataFrame({
        "trading_date": df_train["trading_date"],
        "factor": factor_values,
        "target": df_train[target_col],
    })[valid_mask]

    daily_ics = []
    for dt, grp in eval_df.groupby("trading_date"):
        if len(grp) >= 10 and grp["factor"].std() > 1e-6 and grp["target"].std() > 1e-6:
            r, _ = stats.spearmanr(grp["factor"], grp["target"])
            if not np.isnan(r):
                daily_ics.append(r)

    if len(daily_ics) < 50:
        return {"fitness": -999.0, "mean_daily_ic": 0.0, "coverage_pct": cov_pct, "valid": False}

    daily_ics_arr = np.array(daily_ics)
    mean_ic = float(np.mean(daily_ics_arr))
    std_ic = float(np.std(daily_ics_arr)) + 1e-6
    ic_ir = mean_ic / std_ic
    pct_pos = float(np.mean(daily_ics_arr > 0))

    # Parsimony penalty: penalize deep trees
    parsimony_penalty = 0.005 * n_nodes + 0.01 * depth
    fitness = abs(mean_ic) * 10.0 + ic_ir * 0.5 - parsimony_penalty

    return {
        "fitness": round(fitness, 5),
        "mean_daily_ic": round(mean_ic, 5),
        "abs_mean_ic": round(abs(mean_ic), 5),
        "ic_ir": round(ic_ir, 4),
        "pct_positive": round(pct_pos, 4),
        "coverage_pct": round(cov_pct, 2),
        "depth": depth,
        "nodes": n_nodes,
        "formula": factor_node.to_formula(),
        "valid": True,
    }
