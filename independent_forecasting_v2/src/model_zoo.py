"""Shared Independent Model Zoo, Train-Only Preprocessor, Bounded Hyperparameter Search & Ex-Post Regime Tagger.

Strictly zero cross-track leakage: every preprocessor, imputer, scaler, encoder,
hyperparameter choice, and temperature calibrator is fitted inside the training partition only.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize_scalar
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class StrictTrainOnlyPreprocessor:
    """Fits sector encoding, winsorization bounds, and medians strictly on train_df only."""

    def __init__(self, feature_names: List[str], clip_quantiles: Tuple[float, float] = (0.005, 0.995)) -> None:
        self.feature_names = list(feature_names)
        self.clip_quantiles = clip_quantiles
        self.sector_map: Dict[str, int] = {}
        self.lo_bounds: Dict[str, float] = {}
        self.hi_bounds: Dict[str, float] = {}
        self.active_cols: List[str] = []
        self.is_fitted = False

    def fit(self, train_df: pd.DataFrame) -> "StrictTrainOnlyPreprocessor":
        if "sector_canonical" in train_df.columns:
            secs = sorted(train_df["sector_canonical"].fillna("Unknown").astype(str).unique().tolist())
            self.sector_map = {s: i for i, s in enumerate(secs)}
        work = self._raw(train_df)
        self.active_cols = []
        for col in self.feature_names:
            s = pd.to_numeric(work[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            v = s.dropna()
            if v.empty:
                self.lo_bounds[col] = -1e9
                self.hi_bounds[col] = 1e9
            else:
                self.active_cols.append(col)
                if col == "sector_code":
                    self.lo_bounds[col] = -1.0
                    self.hi_bounds[col] = float(v.max())
                elif col.startswith("fund_missing_") or col.startswith("is_") or col.endswith("_has_coverage_7d") or col.endswith("_has_coverage_30d"):
                    self.lo_bounds[col] = float(v.min())
                    self.hi_bounds[col] = float(v.max())
                else:
                    self.lo_bounds[col] = float(v.quantile(self.clip_quantiles[0]))
                    self.hi_bounds[col] = float(v.quantile(self.clip_quantiles[1]))
        self.is_fitted = True
        return self

    def _raw(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for col in self.feature_names:
            if col == "sector_code":
                if "sector_canonical" in df.columns:
                    out[col] = df["sector_canonical"].fillna("Unknown").astype(str).map(self.sector_map).fillna(-1.0).astype(float)
                else:
                    out[col] = -1.0
            elif col in df.columns:
                out[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            else:
                out[col] = np.nan
        return out

    def transform(self, df: pd.DataFrame, active_only: bool = False) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted on training data first.")
        X = self._raw(df)
        for col in self.feature_names:
            X[col] = X[col].clip(lower=self.lo_bounds[col], upper=self.hi_bounds[col])
        cols = self.active_cols if active_only and self.active_cols else self.feature_names
        return X[cols]

    def fit_transform(self, train_df: pd.DataFrame, active_only: bool = False) -> pd.DataFrame:
        return self.fit(train_df).transform(train_df, active_only=active_only)


def compute_class_sample_weights(y: np.ndarray, mode: str) -> Optional[np.ndarray]:
    if mode == "none":
        return None
    y = np.asarray(y, dtype=int)
    cnts = np.bincount(y, minlength=3).astype(float)
    tot = cnts.sum()
    if mode == "balanced":
        w = {c: tot / (3.0 * max(cnts[c], 1.0)) for c in range(3)}
    elif mode == "sqrt_balanced":
        w = {c: float(np.sqrt(tot / (3.0 * max(cnts[c], 1.0)))) for c in range(3)}
    elif mode == "sideways_boost":
        w = {0: 1.0, 1: 1.35, 2: 1.0}
    else:
        return None
    return np.array([w[int(v)] for v in y], dtype=float)


def fit_temperature_scaler(val_probs: np.ndarray, y_val: np.ndarray) -> float:
    """Fit scalar temperature T strictly on validation data; returns 1.0 if log_loss doesn't improve."""
    p = np.clip(np.asarray(val_probs, dtype=float), 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    y_val = np.asarray(y_val, dtype=int)
    ll0 = float(log_loss(y_val, p, labels=[0, 1, 2]))

    def _apply(T: float) -> np.ndarray:
        lg = np.log(p) / max(T, 1e-4)
        lg -= np.max(lg, axis=1, keepdims=True)
        e = np.exp(lg)
        return e / e.sum(axis=1, keepdims=True)

    opt = minimize_scalar(lambda T: float(log_loss(y_val, _apply(T), labels=[0, 1, 2])), bounds=(0.5, 4.0), method="bounded")
    ll1 = float(log_loss(y_val, _apply(float(opt.x)), labels=[0, 1, 2]))
    return round(float(opt.x), 4) if ll1 < ll0 - 1e-4 else 1.0


def apply_temperature(probs: np.ndarray, T: float) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    if abs(T - 1.0) < 1e-5:
        return p
    lg = np.log(p) / max(T, 1e-4)
    lg -= np.max(lg, axis=1, keepdims=True)
    e = np.exp(lg)
    return e / e.sum(axis=1, keepdims=True)


def generate_search_candidates(family: str, n_trials: int = 8, seed: int = 42) -> List[Dict[str, Any]]:
    """Bounded deterministic search space matching Part 9 ranges."""
    rng = np.random.default_rng(seed)
    cands: List[Dict[str, Any]] = []

    if family == "xgboost":
        anchors = [
            {"max_depth": 3, "learning_rate": 0.03, "min_child_weight": 35, "subsample": 0.80, "colsample_bytree": 0.80, "gamma": 0.5, "reg_alpha": 1.0, "reg_lambda": 10.0, "max_bin": 256, "n_estimators": 400, "class_weight_mode": "balanced"},
            {"max_depth": 4, "learning_rate": 0.03, "min_child_weight": 40, "subsample": 0.75, "colsample_bytree": 0.75, "gamma": 1.0, "reg_alpha": 2.0, "reg_lambda": 20.0, "max_bin": 256, "n_estimators": 400, "class_weight_mode": "sqrt_balanced"},
            {"max_depth": 3, "learning_rate": 0.05, "min_child_weight": 60, "subsample": 0.70, "colsample_bytree": 0.70, "gamma": 2.0, "reg_alpha": 5.0, "reg_lambda": 40.0, "max_bin": 128, "n_estimators": 400, "class_weight_mode": "none"},
            {"max_depth": 5, "learning_rate": 0.02, "min_child_weight": 50, "subsample": 0.80, "colsample_bytree": 0.75, "gamma": 0.0, "reg_alpha": 1.0, "reg_lambda": 15.0, "max_bin": 256, "n_estimators": 500, "class_weight_mode": "sideways_boost"},
        ]
        cands.extend(anchors[:n_trials])
        while len(cands) < n_trials:
            cands.append(
                {
                    "max_depth": int(rng.choice([2, 3, 4, 5, 6])),
                    "learning_rate": round(float(10 ** rng.uniform(-2.0, -1.0)), 4),
                    "min_child_weight": int(rng.choice([5, 15, 30, 50, 80, 100])),
                    "subsample": round(float(rng.uniform(0.60, 1.0)), 2),
                    "colsample_bytree": round(float(rng.uniform(0.60, 1.0)), 2),
                    "gamma": round(float(rng.uniform(0.0, 6.0)), 2),
                    "reg_alpha": round(float(rng.uniform(0.0, 15.0)), 2),
                    "reg_lambda": round(float(10 ** rng.uniform(0.0, 2.0)), 2),
                    "max_bin": int(rng.choice([128, 256, 512])),
                    "n_estimators": 500,
                    "class_weight_mode": str(rng.choice(["none", "balanced", "sqrt_balanced", "sideways_boost"])),
                }
            )
    elif family == "hist_gbdt":
        anchors = [
            {"max_iter": 120, "learning_rate": 0.04, "max_leaf_nodes": 15, "max_depth": 4, "min_samples_leaf": 60, "l2_regularization": 10.0, "max_bins": 255, "max_features": 0.75, "class_weight_mode": "balanced"},
            {"max_iter": 120, "learning_rate": 0.04, "max_leaf_nodes": 31, "max_depth": 5, "min_samples_leaf": 80, "l2_regularization": 15.0, "max_bins": 255, "max_features": 0.75, "class_weight_mode": "sqrt_balanced"},
            {"max_iter": 120, "learning_rate": 0.05, "max_leaf_nodes": 15, "max_depth": 3, "min_samples_leaf": 100, "l2_regularization": 25.0, "max_bins": 128, "max_features": 0.70, "class_weight_mode": "none"},
            {"max_iter": 140, "learning_rate": 0.03, "max_leaf_nodes": 23, "max_depth": 4, "min_samples_leaf": 80, "l2_regularization": 20.0, "max_bins": 255, "max_features": 0.80, "class_weight_mode": "sideways_boost"},
        ]
        cands.extend(anchors[:n_trials])
        while len(cands) < n_trials:
            cands.append(
                {
                    "max_iter": int(rng.choice([80, 120, 160])),
                    "learning_rate": round(float(10 ** rng.uniform(-1.7, -1.0)), 4),
                    "max_leaf_nodes": int(rng.choice([7, 15, 23, 31])),
                    "max_depth": int(rng.choice([3, 4, 5, 6])),
                    "min_samples_leaf": int(rng.choice([30, 60, 100, 150])),
                    "l2_regularization": round(float(10 ** rng.uniform(0.0, 1.8)), 2),
                    "max_bins": int(rng.choice([128, 255])),
                    "max_features": round(float(rng.uniform(0.55, 0.95)), 2),
                    "class_weight_mode": str(rng.choice(["none", "balanced", "sqrt_balanced", "sideways_boost"])),
                }
            )
    elif family == "logistic":
        for c_v in [0.001, 0.01, 0.05, 0.2, 1.0]:
            for cw in ["none", "balanced", "sqrt_balanced"]:
                if len(cands) < n_trials:
                    cands.append({"C": c_v, "class_weight_mode": cw})
    elif family in ("extratrees", "random_forest"):
        anchors = [
            {"n_estimators": 50, "max_depth": 6, "min_samples_leaf": 50, "max_features": 0.6, "class_weight_mode": "balanced"},
            {"n_estimators": 50, "max_depth": 6, "min_samples_leaf": 80, "max_features": 0.5, "class_weight_mode": "sqrt_balanced"},
            {"n_estimators": 50, "max_depth": 6, "min_samples_leaf": 100, "max_features": 0.7, "class_weight_mode": "none"},
            {"n_estimators": 60, "max_depth": 6, "min_samples_leaf": 60, "max_features": 0.5, "class_weight_mode": "sideways_boost"},
        ]
        cands.extend(anchors[:n_trials])
        while len(cands) < n_trials:
            cands.append(
                {
                    "n_estimators": 50,
                    "max_depth": int(rng.choice([4, 5, 6])),
                    "min_samples_leaf": int(rng.choice([30, 60, 100])),
                    "max_features": round(float(rng.uniform(0.4, 0.85)), 2),
                    "class_weight_mode": str(rng.choice(["none", "balanced", "sqrt_balanced", "sideways_boost"])),
                }
            )
    return cands


def fit_classifier_single(
    family: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: Optional[pd.DataFrame],
    y_va: Optional[np.ndarray],
    cfg: Dict[str, Any],
    seed: int = 42,
    use_early_stopping: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """Fit a single classifier family strictly on X_tr."""
    sw = compute_class_sample_weights(y_tr, cfg.get("class_weight_mode", "none"))
    if family == "xgboost":
        p = {
            "objective": "multi:softprob",
            "num_class": 3,
            "eval_metric": "mlogloss",
            "tree_method": "hist",
            "max_depth": int(cfg["max_depth"]),
            "learning_rate": float(cfg["learning_rate"]),
            "n_estimators": int(cfg.get("best_iteration", cfg["n_estimators"])) if not use_early_stopping else int(cfg["n_estimators"]),
            "min_child_weight": float(cfg["min_child_weight"]),
            "subsample": float(cfg["subsample"]),
            "colsample_bytree": float(cfg["colsample_bytree"]),
            "gamma": float(cfg.get("gamma", 0.0)),
            "reg_alpha": float(cfg["reg_alpha"]),
            "reg_lambda": float(cfg["reg_lambda"]),
            "max_bin": int(cfg.get("max_bin", 256)),
            "random_state": seed,
            "n_jobs": -1,
        }
        if use_early_stopping and X_va is not None and y_va is not None:
            p["early_stopping_rounds"] = 25
            m = xgb.XGBClassifier(**p)
            m.fit(X_tr, y_tr, sample_weight=sw, eval_set=[(X_va, y_va)], verbose=False)
            bi = getattr(m, "best_iteration", p["n_estimators"])
            info = {**cfg, "best_iteration": max(20, int(bi) if bi is not None else p["n_estimators"])}
        else:
            m = xgb.XGBClassifier(**p)
            m.fit(X_tr, y_tr, sample_weight=sw, verbose=False)
            info = dict(cfg)
        return m, info

    if family == "hist_gbdt":
        n_it = int(cfg.get("n_iter_fitted", cfg["max_iter"])) if not use_early_stopping else int(cfg["max_iter"])
        m = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=float(cfg["learning_rate"]),
            max_iter=max(20, n_it),
            max_leaf_nodes=int(cfg["max_leaf_nodes"]),
            max_depth=int(cfg["max_depth"]),
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            l2_regularization=float(cfg["l2_regularization"]),
            max_bins=int(cfg.get("max_bins", 255)),
            max_features=float(cfg.get("max_features", 0.8)),
            early_stopping=bool(use_early_stopping),
            validation_fraction=0.15 if use_early_stopping else None,
            n_iter_no_change=12 if use_early_stopping else 10,
            random_state=seed,
        )
        m.fit(X_tr, y_tr, sample_weight=sw)
        info = {**cfg, "n_iter_fitted": max(20, int(m.n_iter_))}
        return m, info

    if family == "logistic":
        m = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(C=float(cfg["C"]), max_iter=400, random_state=seed)),
            ]
        )
        m.fit(X_tr, y_tr, clf__sample_weight=sw)
        return m, dict(cfg)

    if family == "extratrees":
        m = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("clf", ExtraTreesClassifier(n_estimators=int(cfg["n_estimators"]), max_depth=int(cfg["max_depth"]), min_samples_leaf=int(cfg["min_samples_leaf"]), max_features=float(cfg["max_features"]), random_state=seed, n_jobs=-1)),
            ]
        )
        m.fit(X_tr, y_tr, clf__sample_weight=sw)
        return m, dict(cfg)

    if family == "random_forest":
        m = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("clf", RandomForestClassifier(n_estimators=int(cfg["n_estimators"]), max_depth=int(cfg["max_depth"]), min_samples_leaf=int(cfg["min_samples_leaf"]), max_features=float(cfg["max_features"]), random_state=seed, n_jobs=-1)),
            ]
        )
        m.fit(X_tr, y_tr, clf__sample_weight=sw)
        return m, dict(cfg)

    raise ValueError(f"Unknown family: {family}")


def tune_family_on_inner_val(
    family: str,
    X_in_tr: pd.DataFrame,
    y_in_tr: np.ndarray,
    X_in_va: pd.DataFrame,
    y_in_va: np.ndarray,
    n_trials: int = 8,
    seed: int = 42,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Tune hyperparameters strictly on inner chronological validation (select by Macro F1, tie-break Log Loss)."""
    cands = generate_search_candidates(family, n_trials=n_trials, seed=seed)
    logs: List[Dict[str, Any]] = []
    best_cfg: Optional[Dict[str, Any]] = None
    best_key = (-1.0, -1e9)

    for i, c in enumerate(cands):
        t0 = time.time()
        model, info = fit_classifier_single(family, X_in_tr, y_in_tr, X_in_va, y_in_va, c, seed=seed + i, use_early_stopping=True)
        p_va = np.clip(model.predict_proba(X_in_va), 1e-12, 1.0)
        p_va = p_va / p_va.sum(axis=1, keepdims=True)
        pred = np.argmax(p_va, axis=1)
        mf1 = float(f1_score(y_in_va, pred, average="macro", zero_division=0))
        ll = float(log_loss(y_in_va, p_va, labels=[0, 1, 2]))
        acc = float(accuracy_score(y_in_va, pred))
        logs.append(
            {
                "trial": i + 1,
                "family": family,
                "params": info,
                "inner_val_macro_f1": round(mf1, 4),
                "inner_val_accuracy": round(acc, 4),
                "inner_val_log_loss": round(ll, 4),
                "sec": round(time.time() - t0, 2),
            }
        )
        key = (round(mf1, 4), -ll)
        if key > best_key:
            best_key = key
            best_cfg = info

    assert best_cfg is not None
    return best_cfg, logs


def fit_regressor_single(
    family: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: Optional[pd.DataFrame],
    y_va: Optional[np.ndarray],
    seed: int = 42,
) -> Any:
    if family == "xgboost_reg":
        m = xgb.XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            max_depth=3,
            learning_rate=0.02,
            min_child_weight=50,
            subsample=0.75,
            colsample_bytree=0.75,
            reg_alpha=2.0,
            reg_lambda=20.0,
            n_estimators=250,
            early_stopping_rounds=20 if (X_va is not None and y_va is not None) else None,
            random_state=seed,
            n_jobs=-1,
        )
        if X_va is not None and y_va is not None:
            m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        else:
            m.fit(X_tr, y_tr, verbose=False)
        return m
    if family == "hist_gbdt_reg":
        m = HistGradientBoostingRegressor(
            learning_rate=0.03,
            max_iter=100,
            max_leaf_nodes=15,
            max_depth=4,
            min_samples_leaf=80,
            l2_regularization=20.0,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=12,
            random_state=seed,
        )
        m.fit(X_tr, y_tr)
        return m
    if family == "ridge":
        m = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("sc", StandardScaler()),
                ("reg", Ridge(alpha=100.0)),
            ]
        )
        m.fit(X_tr, y_tr)
        return m
    raise ValueError(family)


def build_ex_post_kse100_regime_table(kse100_v2: pd.DataFrame) -> Dict[int, Dict[str, Any]]:
    """Label historical PSX calendar years ex-post ONLY for evaluation reporting (NEVER used as model input!)."""
    idx = kse100_v2.sort_values("trading_date").copy()
    idx["dt"] = pd.to_datetime(idx["trading_date"])
    idx["year"] = idx["dt"].dt.year
    idx["close"] = pd.to_numeric(idx["close"], errors="coerce")
    idx["r1"] = idx["close"].pct_change()

    table: Dict[int, Dict[str, Any]] = {}
    all_vols = []
    raw_yr = {}
    for yr, g in idx.groupby("year"):
        if len(g) < 30:
            continue
        ann_ret = ((float(g["close"].iloc[-1]) / float(g["close"].iloc[0])) - 1.0) * 100.0
        ann_vol = float(g["r1"].std(ddof=0) * np.sqrt(252.0) * 100.0)
        rmax = g["close"].cummax()
        max_dd = float(((g["close"] - rmax) / rmax).min() * 100.0)
        all_vols.append(ann_vol)
        raw_yr[int(yr)] = {"kse100_return_pct": round(ann_ret, 2), "kse100_ann_vol_pct": round(ann_vol, 2), "kse100_max_dd_pct": round(max_dd, 2)}

    med_vol = float(np.median(all_vols)) if all_vols else 18.0
    for yr, d in raw_yr.items():
        ret = d["kse100_return_pct"]
        trend_regime = "STRONG_BULL" if ret >= 15.0 else ("STRONG_BEAR" if ret <= -10.0 else "SIDEWAYS_OR_MILD")
        vol_regime = "HIGH_VOL" if d["kse100_ann_vol_pct"] >= med_vol else "LOW_VOL"
        drawdown_regime = "MAJOR_DRAWDOWN" if d["kse100_max_dd_pct"] <= -15.0 else "NORMAL_DD"
        table[yr] = {
            **d,
            "trend_regime_ex_post": trend_regime,
            "vol_regime_ex_post": vol_regime,
            "drawdown_regime_ex_post": drawdown_regime,
        }
    return table
