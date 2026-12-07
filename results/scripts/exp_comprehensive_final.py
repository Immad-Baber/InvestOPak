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
WF_JSON = SCRATCH / "exp_walkforward_fusion_results.json"
CONS_JSON = SCRATCH / "exp_final_consolidation_results.json"
OUT_JSON = SCRATCH / "exp_comprehensive_final_results.json"

t0 = time.time()
panel = pd.read_parquet(CACHE_PARQUET)
panel["trading_date"] = pd.to_datetime(panel["trading_date"])
for h in (5, 10, 20):
    panel[f"end_{h}d"] = pd.to_datetime(panel[f"end_{h}d"])

# Merge legacy news & KSE proxy for Task 6 exact reproduction
df_c_old = pd.read_parquet(DATA_DIR / "track_c_news_panel.parquet")
kse_df = pd.read_parquet(DATA_DIR / "market_index_kse100_v2.parquet")
if "symbol" not in df_c_old.columns:
    for cc in ("effective_ticker", "canonical_ticker", "ticker"):
        if cc in df_c_old.columns:
            df_c_old.rename(columns={cc: "symbol"}, inplace=True)
            break
df_c_old["trading_date"] = pd.to_datetime(df_c_old["trading_date"])
kse_df["trading_date"] = pd.to_datetime(kse_df["trading_date"])

old_cols = [c for c in OLD_NEWS_11 if c in df_c_old.columns]
df_c_old_ren = df_c_old[["symbol", "trading_date"] + old_cols].rename(columns={c: f"old_{c}" for c in old_cols})
panel = panel.merge(df_c_old_ren, on=["symbol", "trading_date"], how="left")
OLD_NEWS_11_REN = [f"old_{c}" for c in old_cols]

kse = kse_df.sort_values("trading_date").reset_index(drop=True)
mom20 = (kse["close"] / kse["close"].shift(20) - 1.0).fillna(0.0)
kse["hmm_regime_bull"] = (mom20 > 0.02).astype(np.float32)
kse["hmm_regime_bear"] = (mom20 < -0.02).astype(np.float32)
kse["hmm_regime_sideways"] = (1.0 - kse["hmm_regime_bull"] - kse["hmm_regime_bear"]).astype(np.float32)
panel = panel.merge(kse[["trading_date"] + HMM_PROXY_FEATS], on="trading_date", how="left")

# Quantitative Sector Context (SEC_10)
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
NEWS_SENT = [c for c in NEW_NEWS_FEATS if any(k in c for k in ("_sent_", "_pos_share_", "_neg_share_"))]

cons = json.loads(CONS_JSON.read_text(encoding="utf-8"))
RFE12_5D = cons["horizons"]["5d"]["candidates"]["5d_rfe12_twostage"]["features"]
FWD10_10D = cons["horizons"]["10d"]["candidates"]["10d_fwd10_direct"]["features"]
RFE27_20D = cons["horizons"]["20d"]["candidates"]["20d_rfe27_direct"]["features"]

wf_prev = json.loads(WF_JSON.read_text(encoding="utf-8"))
npz_prev = np.load(SCRATCH / "wf_fold_predictions.npz")

SUP_FEATS = list(dict.fromkeys(TECH_FEATS + FUND_FEATS + NEW_NEWS_FEATS + SEC_10 + OLD_NEWS_11_REN + HMM_PROXY_FEATS))
FEAT_IDX = {c: i for i, c in enumerate(SUP_FEATS)}

def eval_metrics(y_true, probs, n_classes, df_meta=None):
    preds = np.argmax(probs, axis=1)
    auc = None
    if len(np.unique(y_true)) == n_classes:
        auc = roc_auc_score(y_true, probs[:, 1]) if n_classes == 2 else roc_auc_score(y_true, probs, multi_class="ovr")
    ece, _ = compute_ece(y_true, probs)
    out = {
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
        out["n_stocks"] = int(df_meta["symbol"].nunique())
        out["n_days"] = int(df_meta["trading_date"].nunique())
    return out

def fit_model(X_tr, y_tr, X_cal, y_cal, X_ev, idx, form, n_classes):
    if form == "direct":
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42)
        clf.fit(X_tr[:, idx], y_tr)
        p_cal_raw = clf.predict_proba(X_cal[:, idx])
        t_opt = fit_temperature(np.log(np.clip(p_cal_raw, 1e-12, 1.0)), y_cal)
        p_cal = apply_temp(p_cal_raw, t_opt)
        p_ev = apply_temp(clf.predict_proba(X_ev[:, idx]), t_opt)
        return p_cal, p_ev, round(float(t_opt), 4)
    else:
        s1 = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42)
        s1.fit(X_tr[:, idx], (y_tr != 1).astype(int))
        mv = y_tr != 1
        s2 = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42)
        s2.fit(X_tr[mv][:, idx], (y_tr[mv] == 2).astype(int))
        def pred_c(X):
            pm, pb = s1.predict_proba(X[:, idx])[:, 1], s2.predict_proba(X[:, idx])[:, 1]
            pc = np.column_stack([pm * (1.0 - pb), 1.0 - pm, pm * pb])
            return pc / pc.sum(axis=1, keepdims=True)
        p_cal_raw = pred_c(X_cal)
        t_opt = fit_temperature(np.log(np.clip(p_cal_raw, 1e-12, 1.0)), y_cal)
        return apply_temp(p_cal_raw, t_opt), apply_temp(pred_c(X_ev), t_opt), round(float(t_opt), 4)

def eval_cov_target(y_true, probs, cal_probs, n_classes, cov_target):
    thr = 0.0 if cov_target >= 0.999 else float(np.quantile(cal_probs.max(axis=1), 1.0 - cov_target))
    max_p = probs.max(axis=1)
    preds = np.argmax(probs, axis=1)
    keep = max_p >= thr
    n_acc = int(keep.sum())
    n_abs = int(len(y_true) - n_acc)
    cov = round(float(keep.mean()), 4)
    auc = None
    if n_acc > 0 and len(np.unique(y_true[keep])) == n_classes:
        auc = roc_auc_score(y_true[keep], probs[keep][:, 1]) if n_classes == 2 else roc_auc_score(y_true[keep], probs[keep], multi_class="ovr")
        return {
            "thr": round(thr, 4),
            "acc": round(float(accuracy_score(y_true[keep], preds[keep])), 4),
            "bal_acc": round(float(balanced_accuracy_score(y_true[keep], preds[keep])), 4),
            "auc_roc": round(float(auc), 4),
            "macro_f1": round(float(f1_score(y_true[keep], preds[keep], average="macro")), 4),
            "actual_coverage": cov,
            "n_accepted": n_acc,
            "n_abstained": n_abs,
        }
    return {"thr": round(thr, 4), "acc": None, "actual_coverage": cov, "n_accepted": n_acc, "n_abstained": n_abs}

out = {"horizons": {}, "oct_nov_2026_repro": {}}

for h in (5, 10, 20):
    sub = panel.dropna(subset=[f"fwd_{h}d", f"end_{h}d"]).copy()
    r = sub[f"fwd_{h}d"].to_numpy()
    if h == 5:
        sub["y"] = np.where(r > 0.02, 2, np.where(r < -0.02, 0, 1))
        n_classes = 3
        red_tech = RFE12_5D
    elif h == 10:
        sub["y"] = np.where(r > 0.025, 2, np.where(r < -0.025, 0, 1))
        n_classes = 3
        red_tech = FWD10_10D
    else:
        sub["y"] = np.where(r > 0.0, 1, 0)
        n_classes = 2
        red_tech = RFE27_20D

    h_res = {"folds_21": {}, "omitted_configs_f19_21": {}, "coverage_tradeoff_f19_21": {}}

    # ---------------------------------------------------------------------
    # A. 21-Fold Historical Expanding-Window Benchmark (2006..2026)
    #    Folds 1..18: T (all), plus T+S on 2020..2023 (Folds 15..18)
    #    Folds 19..21: T reused from wf_prev; plus omitted configs 14..19
    # ---------------------------------------------------------------------
    omitted_pooled = {c: {"cal": [], "ev": []} for c in ("T_S", "T_F_S", "T_N_S", "T_N_F_S", "T_SN_S", "redtech_N_2stg")}
    y_pool_19_21 = []

    for f_idx, ev_yr in enumerate(range(2006, 2027), start=1):
        cal_yr = ev_yr - 1
        tr_end_yr = ev_yr - 2
        d_tr = sorted(sub[sub["yr"] == tr_end_yr]["trading_date"].unique())
        d_cal = sorted(sub[sub["yr"] == cal_yr]["trading_date"].unique())
        purge_tr = set(d_tr[-h:]) if len(d_tr) >= h else set()
        purge_cal = set(d_cal[-h:]) if len(d_cal) >= h else set()

        tr = sub[(sub["yr"] >= 2002) & (sub["yr"] <= tr_end_yr) & (~sub["trading_date"].isin(purge_tr)) & (sub[f"end_{h}d"] < pd.Timestamp(f"{cal_yr}-01-01"))]
        cal = sub[(sub["yr"] == cal_yr) & (~sub["trading_date"].isin(purge_cal)) & (sub[f"end_{h}d"] < pd.Timestamp(f"{ev_yr}-01-01"))]
        ev = sub[sub["yr"] == ev_yr]
        y_tr, y_cal, y_ev = tr["y"].to_numpy(), cal["y"].to_numpy(), ev["y"].to_numpy()

        maj_cls = int(pd.Series(y_tr).value_counts().idxmax())
        maj_acc = round(float(accuracy_score(y_ev, np.full(len(y_ev), maj_cls))), 4)

        fold_entry = {
            "fold": f_idx,
            "train_range": f"{tr['trading_date'].min().date()}..{tr['trading_date'].max().date()}",
            "cal_range": f"{cal['trading_date'].min().date()}..{cal['trading_date'].max().date()}",
            "ev_yr": ev_yr,
            "n_tr": int(len(tr)), "n_cal": int(len(cal)), "n_ev": int(len(ev)),
            "n_stocks": int(ev["symbol"].nunique()), "n_days": int(ev["trading_date"].nunique()),
            "maj_acc": maj_acc,
        }

        if ev_yr <= 2023:
            prep = StrictTrainPreprocessor(SUP_FEATS).fit(tr[SUP_FEATS])
            X_tr, X_cal, X_ev = prep.transform(tr[SUP_FEATS]), prep.transform(cal[SUP_FEATS]), prep.transform(ev[SUP_FEATS])
            idx_t = [FEAT_IDX[c] for c in TECH_FEATS]
            p_cal_t, p_ev_t, _ = fit_model(X_tr, y_tr, X_cal, y_cal, X_ev, idx_t, "direct", n_classes)
            fold_entry["T"] = eval_metrics(y_ev, p_ev_t, n_classes)
            if ev_yr >= 2020:
                idx_ts = [FEAT_IDX[c] for c in TECH_FEATS + SEC_10]
                _, p_ev_ts, _ = fit_model(X_tr, y_tr, X_cal, y_cal, X_ev, idx_ts, "direct", n_classes)
                fold_entry["T_S"] = eval_metrics(y_ev, p_ev_ts, n_classes)
            print(f"[{h:2d}D Fold {f_idx:2d} {ev_yr}] n_tr={len(tr):6d} n_ev={len(ev):5d} stks={ev['symbol'].nunique():3d} | T={fold_entry['T']['acc']:.4f} (AUC={fold_entry['T']['auc_roc']}) | Maj={maj_acc:.4f}", flush=True)
        else:
            # Reuse T from exp_walkforward_fusion_results.json (Folds 19, 20, 21 == F1, F2, F3)
            wf_fid = ev_yr - 2023
            wf_fk = f"fold{wf_fid}_{ev_yr}"
            fold_entry["T"] = wf_prev["horizons"][f"{h}d"]["models"]["E01_T"]["folds"][wf_fk]["eval"]
            y_pool_19_21.append(y_ev)

            # Run omitted configs 14..19
            prep = StrictTrainPreprocessor(SUP_FEATS).fit(tr[SUP_FEATS])
            X_tr, X_cal, X_ev = prep.transform(tr[SUP_FEATS]), prep.transform(cal[SUP_FEATS]), prep.transform(ev[SUP_FEATS])
            omitted_defs = [
                ("T_S", TECH_FEATS + SEC_10, "direct"),
                ("T_F_S", TECH_FEATS + FUND_FEATS + SEC_10, "direct"),
                ("T_N_S", TECH_FEATS + NEW_NEWS_FEATS + SEC_10, "direct"),
                ("T_N_F_S", TECH_FEATS + NEW_NEWS_FEATS + FUND_FEATS + SEC_10, "direct"),
                ("T_SN_S", TECH_FEATS + NEWS_SENT + SEC_10, "direct"),
                ("redtech_N_2stg", red_tech + NEW_NEWS_FEATS + (FUND_FEATS if h == 20 else []), "two_stage" if h in (5, 10) else "direct"),
            ]
            for oname, fcols, form in omitted_defs:
                idx = [FEAT_IDX[c] for c in dict.fromkeys(fcols)]
                p_cal_o, p_ev_o, _ = fit_model(X_tr, y_tr, X_cal, y_cal, X_ev, idx, form, n_classes)
                m_ev_o = eval_metrics(y_ev, p_ev_o, n_classes)
                h_res["omitted_configs_f19_21"].setdefault(oname, {"k": len(idx), "formulation": form, "folds": {}})
                h_res["omitted_configs_f19_21"][oname]["folds"][wf_fk] = m_ev_o
                omitted_pooled[oname]["cal"].append(p_cal_o)
                omitted_pooled[oname]["ev"].append(p_ev_o)
                print(f"[{h:2d}D Fold {f_idx:2d} {ev_yr}] {oname:14s} (k={len(idx):3d}) | Eval={m_ev_o['acc']:.4f} Bal={m_ev_o['bal_acc']:.4f} F1={m_ev_o['macro_f1']:.4f} AUC={m_ev_o['auc_roc']:.4f}", flush=True)

        h_res["folds_21"][str(ev_yr)] = fold_entry

    # Pooled omitted configs & 75%/50%/30%/20%/10% coverage tradeoffs (Folds 19..21)
    y_pool = np.concatenate(y_pool_19_21)
    for oname, d_o in omitted_pooled.items():
        p_ev_p = np.vstack(d_o["ev"])
        p_cal_p = np.vstack(d_o["cal"])
        pm = eval_metrics(y_pool, p_ev_p, n_classes)
        ann = [h_res["omitted_configs_f19_21"][oname]["folds"][f"fold{i}_{2023+i}"]["acc"] for i in (1, 2, 3)]
        pm["mean_annual_acc"], pm["std_annual_acc"], pm["worst_year_acc"] = round(float(np.mean(ann)), 4), round(float(np.std(ann, ddof=1)), 4), round(float(np.min(ann)), 4)
        h_res["omitted_configs_f19_21"][oname]["pooled"] = pm
        h_res["coverage_tradeoff_f19_21"][oname] = {
            f"{int(tc*100)}pct": eval_cov_target(y_pool, p_ev_p, p_cal_p, n_classes, tc)
            for tc in (1.00, 0.75, 0.50, 0.30, 0.20, 0.10)
        }

    # Also compute 75% (and 100/50/30/20/10%) coverage for E01_T, E02_T_F, E05_T_SN, E09_T_H using saved npz + Cal
    # For E01_T, E02_T_F, E05_T_SN, E09_T_H we can quickly refit/or check if we need Cal probs:
    # Actually we need Cal probs for exact 75% quantile! Fitting E01_T, E02_T_F, E05_T_SN, E09_T_H on Folds 19-21 is only 12 tiny fits or we can use wf_fold_predictions + 100/75/50/30/20/10 directly on the same Folds 19-21! Let's run those 4 shortlisted configs for exact 75% Cal-threshold!
    for sc_name, sc_feats in [("E01_T", TECH_FEATS), ("E02_T_F", TECH_FEATS + FUND_FEATS), ("E05_T_SN", TECH_FEATS + NEWS_SENT)]:
        p_cals, p_evs = [], []
        for f_id, ev_yr in ((1, 2024), (2, 2025), (3, 2026)):
            cal_yr, tr_end_yr = ev_yr - 1, ev_yr - 2
            d_tr = sorted(sub[sub["yr"] == tr_end_yr]["trading_date"].unique())
            d_cal = sorted(sub[sub["yr"] == cal_yr]["trading_date"].unique())
            p_tr = set(d_tr[-h:]) if len(d_tr) >= h else set()
            p_c = set(d_cal[-h:]) if len(d_cal) >= h else set()
            tr = sub[(sub["yr"] <= tr_end_yr) & (~sub["trading_date"].isin(p_tr)) & (sub[f"end_{h}d"] < pd.Timestamp(f"{cal_yr}-01-01"))]
            cal = sub[(sub["yr"] == cal_yr) & (~sub["trading_date"].isin(p_c)) & (sub[f"end_{h}d"] < pd.Timestamp(f"{ev_yr}-01-01"))]
            prep = StrictTrainPreprocessor(sc_feats).fit(tr[sc_feats])
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42).fit(prep.transform(tr[sc_feats]), tr["y"].to_numpy())
            pc_raw = clf.predict_proba(prep.transform(cal[sc_feats]))
            t_opt = fit_temperature(np.log(np.clip(pc_raw, 1e-12, 1.0)), cal["y"].to_numpy())
            p_cals.append(apply_temp(pc_raw, t_opt))
            p_evs.append(npz_prev[f"{h}d_{sc_name}_f{f_id}_ev"])
        p_cal_all = np.vstack(p_cals)
        p_ev_all = np.vstack(p_evs)
        h_res["coverage_tradeoff_f19_21"][sc_name] = {
            f"{int(tc*100)}pct": eval_cov_target(y_pool, p_ev_all, p_cal_all, n_classes, tc)
            for tc in (1.00, 0.75, 0.50, 0.30, 0.20, 0.10)
        }

    out["horizons"][f"{h}d"] = h_res

    # ---------------------------------------------------------------------
    # B. Task 6: Exact Reproduction of October-November 2026 Results
    # ---------------------------------------------------------------------
    all_dates = sorted(panel["trading_date"].unique())
    d2023 = [d for d in all_dates if d.year == 2023]
    d2024 = [d for d in all_dates if d.year == 2024]
    p23, p24 = set(d2023[-h:]), set(d2024[-h:])
    tr_v2 = sub[(sub["yr"] <= 2023) & (~sub["trading_date"].isin(p23)) & (sub[f"end_{h}d"] < pd.Timestamp("2024-01-01"))]
    cal_v2 = sub[(sub["yr"] == 2024) & (~sub["trading_date"].isin(p24)) & (sub[f"end_{h}d"] < pd.Timestamp("2025-01-01"))]
    ev_uns = sub[sub["trading_date"] > pd.Timestamp("2026-10-01")]
    y_tr_v2, y_cal_v2, y_uns = tr_v2["y"].to_numpy(), cal_v2["y"].to_numpy(), ev_uns["y"].to_numpy()

    maj_cls_u = int(pd.Series(y_tr_v2).value_counts().idxmax())
    if h == 5:
        dir_u = np.where(ev_uns["ret_5d"].fillna(0) > 0.02, 2, np.where(ev_uns["ret_5d"].fillna(0) < -0.02, 0, 1))
        repro_list = [
            ("1_tech_only", TECH_FEATS, "direct"),
            ("10_prod_equiv_old_news", TECH_FEATS + OLD_NEWS_11_REN, "direct"),
            ("5_tech_sec", TECH_FEATS + SEC_10, "direct"),
            ("12_redtech_news_v2_twostage", red_tech + NEW_NEWS_FEATS, "two_stage"),
        ]
    elif h == 10:
        dir_u = np.where(ev_uns["ret_10d"].fillna(0) > 0.025, 2, np.where(ev_uns["ret_10d"].fillna(0) < -0.025, 0, 1))
        repro_list = [
            ("1_tech_only", TECH_FEATS, "direct"),
            ("10_prod_equiv_old_news", TECH_FEATS + OLD_NEWS_11_REN + HMM_PROXY_FEATS, "direct"),
            ("3_tech_news_v2", TECH_FEATS + NEW_NEWS_FEATS, "direct"),
            ("7_tech_fund_news_v2_sec", TECH_FEATS + FUND_FEATS + NEW_NEWS_FEATS + SEC_10, "direct"),
        ]
    else:
        dir_u = np.where(ev_uns["ret_20d"].fillna(0) > 0.0, 1, 0)
        repro_list = [
            ("1_tech_only", TECH_FEATS, "direct"),
            ("6_tech_fund_sec", TECH_FEATS + FUND_FEATS + SEC_10, "direct"),
        ]

    prep_u = StrictTrainPreprocessor(SUP_FEATS).fit(tr_v2[SUP_FEATS])
    X_tr_u, X_cal_u, X_uns_u = prep_u.transform(tr_v2[SUP_FEATS]), prep_u.transform(cal_v2[SUP_FEATS]), prep_u.transform(ev_uns[SUP_FEATS])

    u_res = {
        "train_range": f"{tr_v2['trading_date'].min().date()}..{tr_v2['trading_date'].max().date()}",
        "cal_range": f"{cal_v2['trading_date'].min().date()}..{cal_v2['trading_date'].max().date()}",
        "forecast_dates": sorted(ev_uns["trading_date"].dt.strftime("%Y-%m-%d").unique().tolist()),
        "n_obs": int(len(ev_uns)),
        "n_stocks": int(ev_uns["symbol"].nunique()),
        "n_days": int(ev_uns["trading_date"].nunique()),
        "majority_baseline_acc": round(float(accuracy_score(y_uns, np.full(len(y_uns), maj_cls_u))), 4),
        "directional_baseline_acc": round(float(accuracy_score(y_uns, dir_u)), 4),
        "models": {},
    }
    for rname, rfeats, rform in repro_list:
        f_u = list(dict.fromkeys(rfeats))
        idx = [FEAT_IDX[c] for c in f_u]
        _, p_uns, temp_u = fit_model(X_tr_u, y_tr_v2, X_cal_u, y_cal_v2, X_uns_u, idx, rform, n_classes)
        m_u = eval_metrics(y_uns, p_uns, n_classes, ev_uns)
        m_u["k"] = len(f_u)
        m_u["formulation"] = rform
        m_u["temperature"] = temp_u
        m_u["coverage"] = 1.0
        u_res["models"][rname] = m_u
        print(f"[OCT-NOV {h:2d}D] {rname:28s} (k={len(f_u):3d}) | n={len(y_uns)} Acc={m_u['acc']:.4f} Bal={m_u['bal_acc']:.4f} F1={m_u['macro_f1']:.4f} AUC={m_u['auc_roc']}", flush=True)
    out["oct_nov_2026_repro"][f"{h}d"] = u_res

OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"\nCompleted comprehensive final experiment in {(time.time() - t0)/60:.1f} min. Saved to {OUT_JSON}", flush=True)
