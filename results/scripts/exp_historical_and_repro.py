import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)

sys.path.insert(0, r"c:\Users\FastComputer\Downloads\psx prototype\PSX-prototype-")
from investopak_fusion_research.preprocessor import StrictTrainPreprocessor
from investopak_fusion_research.train_purged_v3_models import (
    DATA_DIR,
    FUND_FEATS,
    HMM_PROXY_FEATS,
    NEWS_FEATS as OLD_NEWS_11,
    TECH_FEATS,
    apply_temp,
    compute_brier,
    compute_ece,
    fit_temperature,
)

SCRATCH = Path(r"C:\Users\FastComputer\.gemini\antigravity\brain\39e19d09-0fd8-42d2-838e-da00c7ef80da\scratch")
CACHE_PARQUET = SCRATCH / "cached_wf_panel.parquet"
OUT_JSON = SCRATCH / "exp_historical_and_repro_results.json"

t0 = time.time()
panel = pd.read_parquet(CACHE_PARQUET)
panel["trading_date"] = pd.to_datetime(panel["trading_date"])
for h in (5, 10, 20):
    panel[f"end_{h}d"] = pd.to_datetime(panel[f"end_{h}d"])

# Merge old news (for Oct-Nov 2026 legacy prod_equiv reproduction)
df_c_old = pd.read_parquet(DATA_DIR / "track_c_news_panel.parquet")
if "symbol" not in df_c_old.columns:
    for cc in ("effective_ticker", "canonical_ticker", "ticker"):
        if cc in df_c_old.columns:
            df_c_old.rename(columns={cc: "symbol"}, inplace=True)
            break
df_c_old["trading_date"] = pd.to_datetime(df_c_old["trading_date"])
old_cols = [c for c in OLD_NEWS_11 if c in df_c_old.columns]
df_c_old_ren = df_c_old[["symbol", "trading_date"] + old_cols].rename(columns={c: f"old_{c}" for c in old_cols})
panel = panel.merge(df_c_old_ren, on=["symbol", "trading_date"], how="left")
OLD_NEWS_REN = [f"old_{c}" for c in old_cols]

# KSE-100 causal proxy (for Oct-Nov 2026 10D prod_equiv reproduction)
kse_df = pd.read_parquet(DATA_DIR / "market_index_kse100_v2.parquet")
kse_df["trading_date"] = pd.to_datetime(kse_df["trading_date"])
kse = kse_df.sort_values("trading_date").reset_index(drop=True)
mom20 = (kse["close"] / kse["close"].shift(20) - 1.0).fillna(0.0)
kse["hmm_regime_bull"] = (mom20 > 0.02).astype(np.float32)
kse["hmm_regime_bear"] = (mom20 < -0.02).astype(np.float32)
kse["hmm_regime_sideways"] = (1.0 - kse["hmm_regime_bull"] - kse["hmm_regime_bear"]).astype(np.float32)
panel = panel.merge(kse[["trading_date"] + HMM_PROXY_FEATS], on="trading_date", how="left")

# Sector Context (SEC_10)
def loo_mean(df, grp_cols, val_col):
    s = df.groupby(grp_cols)[val_col].transform("sum")
    c = df.groupby(grp_cols)[val_col].transform("count")
    v = df[val_col]
    return np.where(c > 1, (s - v.fillna(0.0)) / np.where(v.notna(), c - 1, c), np.nan)

panel["_above50"] = (panel["dist_sma_50_pct"] > 0).astype(np.float32)
panel["sec_ret_5d"] = loo_mean(panel, ["trading_date", "sector_canonical"], "ret_5d")
panel["sec_ret_10d"] = loo_mean(panel, ["trading_date", "sector_canonical"], "ret_10d")
panel["sec_ret_20d"] = loo_mean(panel, ["trading_date", "sector_canonical"], "ret_20d")
panel["sec_ret_60d"] = loo_mean(panel, ["trading_date", "sector_canonical"], "ret_60d")
panel["sec_vol_20d"] = loo_mean(panel, ["trading_date", "sector_canonical"], "vol_20d")
panel["sec_breadth_sma50"] = loo_mean(panel, ["trading_date", "sector_canonical"], "_above50")
panel["rel_ret_5d_vs_sec"] = panel["ret_5d"] - panel["sec_ret_5d"]
panel["rel_ret_20d_vs_sec"] = panel["ret_20d"] - panel["sec_ret_20d"]
panel["sec_rel_20d_vs_kse"] = panel["sec_ret_20d"] - panel["mkt_kse100_ret_20d"]
panel["sec_rel_60d_vs_kse"] = panel["sec_ret_60d"] - panel["mkt_kse100_ret_60d"]
SEC_10 = [
    "sec_ret_5d", "sec_ret_10d", "sec_ret_20d", "sec_ret_60d", "sec_vol_20d",
    "sec_breadth_sma50", "rel_ret_5d_vs_sec", "rel_ret_20d_vs_sec",
    "sec_rel_20d_vs_kse", "sec_rel_60d_vs_kse",
]

NEW_NEWS_FEATS = [c for c in panel.columns if c.startswith("news_")]
cons = json.loads((SCRATCH / "exp_final_consolidation_results.json").read_text(encoding="utf-8"))
RFE12_5D = cons["horizons"]["5d"]["candidates"]["5d_rfe12_twostage"]["features"]
FWD10_10D = cons["horizons"]["10d"]["candidates"]["10d_fwd10_direct"]["features"]
RFE27_20D = cons["horizons"]["20d"]["candidates"]["20d_rfe27_direct"]["features"]

def eval_full(y_true, probs, n_classes, df_meta=None):
    preds = np.argmax(probs, axis=1)
    auc = None
    if len(np.unique(y_true)) == n_classes:
        auc = roc_auc_score(y_true, probs[:, 1]) if n_classes == 2 else roc_auc_score(y_true, probs, multi_class="ovr")
    ece, _ = compute_ece(y_true, probs)
    res = {
        "n": int(len(y_true)),
        "acc": round(float(accuracy_score(y_true, preds)), 4),
        "bal_acc": round(float(balanced_accuracy_score(y_true, preds)), 4),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro")), 4),
        "auc_roc": round(float(auc), 4) if auc is not None else None,
        "log_loss": round(float(log_loss(y_true, probs, labels=list(range(n_classes)))), 4),
        "brier": round(compute_brier(y_true, probs, n_classes), 4),
        "ece": round(float(ece), 4),
        "actual_dist": {str(c): int((y_true == c).sum()) for c in range(n_classes)},
        "pred_dist": {str(c): int((preds == c).sum()) for c in range(n_classes)},
        "confusion_matrix": confusion_matrix(y_true, preds, labels=list(range(n_classes))).tolist(),
    }
    if df_meta is not None:
        res["n_stocks"] = int(df_meta["symbol"].nunique())
        res["n_days"] = int(df_meta["trading_date"].nunique())
        res["date_min"] = str(df_meta["trading_date"].min().date())
        res["date_max"] = str(df_meta["trading_date"].max().date())
    return res

def run_direct(tr, cal, ev, fcols, n_classes):
    prep = StrictTrainPreprocessor(fcols).fit(tr[fcols])
    X_tr, X_cal, X_ev = prep.transform(tr[fcols]), prep.transform(cal[fcols]), prep.transform(ev[fcols])
    y_tr, y_cal = tr["y"].to_numpy(), cal["y"].to_numpy()
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42).fit(X_tr, y_tr)
    t_opt = fit_temperature(np.log(np.clip(clf.predict_proba(X_cal), 1e-12, 1.0)), y_cal)
    return apply_temp(clf.predict_proba(X_cal), t_opt), apply_temp(clf.predict_proba(X_ev), t_opt), round(float(t_opt), 4)

def run_twostage(tr, cal, ev, fcols):
    prep = StrictTrainPreprocessor(fcols).fit(tr[fcols])
    X_tr = prep.transform(tr[fcols])
    y_tr, y_cal = tr["y"].to_numpy(), cal["y"].to_numpy()
    s1 = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42).fit(X_tr, (y_tr != 1).astype(int))
    mv = y_tr != 1
    s2 = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42).fit(X_tr[mv], (y_tr[mv] == 2).astype(int))
    def pred_c(df_t):
        Xt = prep.transform(df_t[fcols])
        pm, pb = s1.predict_proba(Xt)[:, 1], s2.predict_proba(Xt)[:, 1]
        pc = np.column_stack([pm * (1.0 - pb), 1.0 - pm, pm * pb])
        return pc / pc.sum(axis=1, keepdims=True)
    p_cal_raw = pred_c(cal)
    t_opt = fit_temperature(np.log(np.clip(p_cal_raw, 1e-12, 1.0)), y_cal)
    return apply_temp(p_cal_raw, t_opt), apply_temp(pred_c(ev), t_opt), round(float(t_opt), 4)

out = {"historical_t_2006_2023": {}, "missing_fusion_2024_2026": {}, "oct_nov_2026_repro": {}}

for h in (5, 10, 20):
    sub = panel.dropna(subset=[f"fwd_{h}d", f"end_{h}d"]).copy()
    r = sub[f"fwd_{h}d"].to_numpy()
    if h == 5:
        sub["y"] = np.where(r > 0.02, 2, np.where(r < -0.02, 0, 1))
        n_classes, red_tech = 3, RFE12_5D
    elif h == 10:
        sub["y"] = np.where(r > 0.025, 2, np.where(r < -0.025, 0, 1))
        n_classes, red_tech = 3, FWD10_10D
    else:
        sub["y"] = np.where(r > 0.0, 1, 0)
        n_classes, red_tech = 2, RFE27_20D

    # 1. Historical T-only (Folds 1..18: Eval 2006..2023)
    hist_res = {}
    for idx_f, ev_yr in enumerate(range(2006, 2024), start=1):
        cal_yr, tr_end_yr = ev_yr - 1, ev_yr - 2
        d_tr = sorted(sub[sub["yr"] == tr_end_yr]["trading_date"].unique())
        d_cal = sorted(sub[sub["yr"] == cal_yr]["trading_date"].unique())
        p_tr = set(d_tr[-h:]) if len(d_tr) >= h else set()
        p_cal = set(d_cal[-h:]) if len(d_cal) >= h else set()

        tr = sub[(sub["yr"] >= 2002) & (sub["yr"] <= tr_end_yr) & (~sub["trading_date"].isin(p_tr)) & (sub[f"end_{h}d"] < pd.Timestamp(f"{cal_yr}-01-01"))]
        cal = sub[(sub["yr"] == cal_yr) & (~sub["trading_date"].isin(p_cal)) & (sub[f"end_{h}d"] < pd.Timestamp(f"{ev_yr}-01-01"))]
        ev = sub[sub["yr"] == ev_yr]
        _, p_ev, t_opt = run_direct(tr, cal, ev, TECH_FEATS, n_classes)
        m_ev = eval_full(ev["y"].to_numpy(), p_ev, n_classes, ev)
        maj_cls = int(pd.Series(tr["y"].to_numpy()).value_counts().idxmax())
        maj_acc = round(float((ev["y"].to_numpy() == maj_cls).mean()), 4)
        hist_res[f"fold{idx_f}_{ev_yr}"] = {
            "tr_dates": f"{tr['trading_date'].min().date()}..{tr['trading_date'].max().date()}",
            "cal_dates": f"{cal['trading_date'].min().date()}..{cal['trading_date'].max().date()}",
            "n_tr": int(len(tr)), "n_cal": int(len(cal)), "maj_acc": maj_acc, "eval": m_ev,
        }
        print(f"[{h:2d}D Hist F{idx_f:02d} {ev_yr}] n_tr={len(tr):6d} n_ev={len(ev):5d} stks={m_ev['n_stocks']:3d} | T_Acc={m_ev['acc']:.4f} AUC={m_ev['auc_roc']} (Maj={maj_acc:.4f})", flush=True)
    out["historical_t_2006_2023"][f"{h}d"] = hist_res

    # 2. Missing Fusion Configs (16: T+N+S, 17: T+N+F+S, 19: RedTech+News_v2 two-stage) on 2024..2026
    miss_res = {}
    for f_id, tr_end_yr, cal_yr, ev_yr in [(1, 2022, 2023, 2024), (2, 2023, 2024, 2025), (3, 2024, 2025, 2026)]:
        d_tr = sorted(sub[sub["yr"] == tr_end_yr]["trading_date"].unique())
        d_cal = sorted(sub[sub["yr"] == cal_yr]["trading_date"].unique())
        p_tr = set(d_tr[-h:]) if len(d_tr) >= h else set()
        p_cal = set(d_cal[-h:]) if len(d_cal) >= h else set()
        tr = sub[(sub["yr"] <= tr_end_yr) & (~sub["trading_date"].isin(p_tr)) & (sub[f"end_{h}d"] < pd.Timestamp(f"{cal_yr}-01-01"))]
        cal = sub[(sub["yr"] == cal_yr) & (~sub["trading_date"].isin(p_cal)) & (sub[f"end_{h}d"] < pd.Timestamp(f"{ev_yr}-01-01"))]
        ev = sub[sub["yr"] == ev_yr]
        y_ev = ev["y"].to_numpy()

        for cname, fcols, mode in [
            ("16_T_N_S", TECH_FEATS + NEW_NEWS_FEATS + SEC_10, "direct"),
            ("17_T_N_F_S", TECH_FEATS + NEW_NEWS_FEATS + FUND_FEATS + SEC_10, "direct"),
            ("19_RedTech_N_2stage", red_tech + NEW_NEWS_FEATS + (FUND_FEATS if h == 20 else []), "twostage" if h in (5, 10) else "direct"),
        ]:
            fcols_u = list(dict.fromkeys(fcols))
            if mode == "twostage":
                p_cal, p_ev, t_opt = run_twostage(tr, cal, ev, fcols_u)
            else:
                p_cal, p_ev, t_opt = run_direct(tr, cal, ev, fcols_u, n_classes)
            miss_res.setdefault(cname, {"k": len(fcols_u), "mode": mode, "folds": {}})
            miss_res[cname]["folds"][f"fold{f_id}_{ev_yr}"] = {"cal": eval_full(cal["y"].to_numpy(), p_cal, n_classes), "eval": eval_full(y_ev, p_ev, n_classes)}
            print(f"[{h:2d}D Miss F{f_id} {ev_yr}] {cname:20s} | Eval={miss_res[cname]['folds'][f'fold{f_id}_{ev_yr}']['eval']['acc']:.4f}", flush=True)
    out["missing_fusion_2024_2026"][f"{h}d"] = miss_res

    # 3. Exact Oct-Nov 2026 Reproduction (from exp_final_multimodal_v2.py protocol)
    all_dates = sorted(panel["trading_date"].unique())
    d2023 = [d for d in all_dates if d.year == 2023]
    d2024 = [d for d in all_dates if d.year == 2024]
    tr = sub[(sub["yr"] <= 2023) & (~sub["trading_date"].isin(set(d2023[-h:]))) & (sub[f"end_{h}d"] < pd.Timestamp("2024-01-01"))]
    cal = sub[(sub["yr"] == 2024) & (~sub["trading_date"].isin(set(d2024[-h:]))) & (sub[f"end_{h}d"] < pd.Timestamp("2025-01-01"))]
    ev_uns = sub[sub["trading_date"] > pd.Timestamp("2026-10-01")]
    y_uns = ev_uns["y"].to_numpy()

    prod_feats = TECH_FEATS + OLD_NEWS_REN if h == 5 else (TECH_FEATS + OLD_NEWS_REN + HMM_PROXY_FEATS if h == 10 else TECH_FEATS + FUND_FEATS + OLD_NEWS_REN)
    oct_models = [("10_prod_equiv_old_news", prod_feats, "direct")]
    if h == 5:
        oct_models.extend([("5_tech_sec", TECH_FEATS + SEC_10, "direct"), ("12_redtech_news_v2_twostage", red_tech + NEW_NEWS_FEATS, "twostage")])
    elif h == 10:
        oct_models.extend([("3_tech_news_v2", TECH_FEATS + NEW_NEWS_FEATS, "direct"), ("7_tech_fund_news_v2_sec", TECH_FEATS + FUND_FEATS + NEW_NEWS_FEATS + SEC_10, "direct")])

    # Baselines for Oct-Nov
    maj_cls = int(pd.Series(tr["y"].to_numpy()).value_counts().idxmax())
    if h == 5:
        dir_p = np.where(ev_uns["ret_5d"].fillna(0) > 0.02, 2, np.where(ev_uns["ret_5d"].fillna(0) < -0.02, 0, 1))
    elif h == 10:
        dir_p = np.where(ev_uns["ret_10d"].fillna(0) > 0.025, 2, np.where(ev_uns["ret_10d"].fillna(0) < -0.025, 0, 1))
    else:
        dir_p = np.where(ev_uns["ret_20d"].fillna(0) > 0.0, 1, 0)

    oct_res = {
        "n_uns": int(len(ev_uns)),
        "tr_cutoff": str(tr["trading_date"].max().date()),
        "cal_dates": f"{cal['trading_date'].min().date()}..{cal['trading_date'].max().date()}",
        "eval_dates": f"{ev_uns['trading_date'].min().date()}..{ev_uns['trading_date'].max().date()}" if len(ev_uns) else None,
        "maj_acc": round(float((y_uns == maj_cls).mean()), 4) if len(y_uns) else None,
        "dir_acc": round(float((y_uns == dir_p).mean()), 4) if len(y_uns) else None,
        "models": {},
    }
    if h in (5, 10):
        for cname, fcols, mode in oct_models:
            fcols_u = list(dict.fromkeys(fcols))
            if mode == "twostage":
                _, p_uns, t_opt = run_twostage(tr, cal, ev_uns, fcols_u)
            else:
                _, p_uns, t_opt = run_direct(tr, cal, ev_uns, fcols_u, n_classes)
            oct_res["models"][cname] = {"k": len(fcols_u), "mode": mode, "temp": t_opt, "features": fcols_u, "eval": eval_full(y_uns, p_uns, n_classes, ev_uns)}
            print(f"[{h:2d}D OctNov] {cname:28s}: n={len(y_uns)} acc={oct_res['models'][cname]['eval']['acc']} bal={oct_res['models'][cname]['eval']['bal_acc']} f1={oct_res['models'][cname]['eval']['macro_f1']} auc={oct_res['models'][cname]['eval']['auc_roc']}", flush=True)
    out["oct_nov_2026_repro"][f"{h}d"] = oct_res

OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"\nCompleted historical + missing + OctNov repro in {(time.time() - t0)/60:.1f} min. Saved to {OUT_JSON}", flush=True)
