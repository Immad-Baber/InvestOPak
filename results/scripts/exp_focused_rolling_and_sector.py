import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    roc_auc_score,
)

sys.path.insert(0, r"c:\Users\FastComputer\Downloads\psx prototype\PSX-prototype-")
from investopak_fusion_research.preprocessor import StrictTrainPreprocessor
from investopak_fusion_research.train_purged_v3_models import (
    FUND_FEATS,
    TECH_FEATS,
    apply_temp,
    compute_brier,
    compute_ece,
    fit_temperature,
)

SCRATCH = Path(r"C:\Users\FastComputer\.gemini\antigravity\brain\39e19d09-0fd8-42d2-838e-da00c7ef80da\scratch")
CACHE_PARQUET = SCRATCH / "cached_wf_panel.parquet"
WF_JSON = SCRATCH / "exp_walkforward_fusion_results.json"
OUT_JSON = SCRATCH / "exp_focused_rolling_sector_results.json"

t0 = time.time()
panel = pd.read_parquet(CACHE_PARQUET)
panel["trading_date"] = pd.to_datetime(panel["trading_date"])
for h in (5, 10, 20):
    panel[f"end_{h}d"] = pd.to_datetime(panel[f"end_{h}d"])

NEW_NEWS_FEATS = [c for c in panel.columns if c.startswith("news_")]
NEWS_SENT = [c for c in NEW_NEWS_FEATS if any(k in c for k in ("_sent_", "_pos_share_", "_neg_share_"))]

# Leave-one-out Quantitative Sector Context (10 features)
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

SUP_FEATS = TECH_FEATS + FUND_FEATS + NEW_NEWS_FEATS + SEC_10
FEAT_IDX = {c: i for i, c in enumerate(SUP_FEATS)}
FOLDS = [(1, 2022, 2023, 2024), (2, 2023, 2024, 2025), (3, 2024, 2025, 2026)]

wf_prev = json.loads(WF_JSON.read_text(encoding="utf-8"))

def eval_metrics(y_true, probs, n_classes):
    preds = np.argmax(probs, axis=1)
    auc = roc_auc_score(y_true, probs[:, 1]) if n_classes == 2 else roc_auc_score(y_true, probs, multi_class="ovr")
    ece, _ = compute_ece(y_true, probs)
    return {
        "n": int(len(y_true)),
        "acc": round(float(accuracy_score(y_true, preds)), 4),
        "bal_acc": round(float(balanced_accuracy_score(y_true, preds)), 4),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro")), 4),
        "auc_roc": round(float(auc), 4),
        "log_loss": round(float(log_loss(y_true, probs, labels=list(range(n_classes)))), 4),
        "brier": round(compute_brier(y_true, probs, n_classes), 4),
        "ece": round(float(ece), 4),
    }

def select_rn_window(sub_df, tr_start_yr, tr_end_yr, h):
    d_inner = sorted(sub_df[sub_df["yr"] == tr_end_yr - 1]["trading_date"].unique())
    d_val = sorted(sub_df[sub_df["yr"] == tr_end_yr]["trading_date"].unique())
    p_inner = set(d_inner[-h:]) if len(d_inner) >= h else set()
    p_val = set(d_val[-h:]) if len(d_val) >= h else set()

    tr_in = sub_df[(sub_df["yr"] >= tr_start_yr) & (sub_df["yr"] < tr_end_yr) & (~sub_df["trading_date"].isin(p_inner)) & (sub_df[f"end_{h}d"] < pd.Timestamp(f"{tr_end_yr}-01-01"))]
    va_in = sub_df[(sub_df["yr"] == tr_end_yr) & (~sub_df["trading_date"].isin(p_val)) & (sub_df[f"end_{h}d"] < pd.Timestamp(f"{tr_end_yr + 1}-01-01"))]

    fcols = TECH_FEATS + NEW_NEWS_FEATS
    prep = StrictTrainPreprocessor(fcols)
    prep.fit(tr_in[fcols])
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42)
    clf.fit(prep.transform(tr_in[fcols]), tr_in["y"].to_numpy())
    pi = permutation_importance(clf, prep.transform(va_in[fcols]), va_in["y"].to_numpy(), scoring="neg_log_loss", n_repeats=3, random_state=42, n_jobs=-1)
    nb = len(TECH_FEATS)
    imps = [(NEW_NEWS_FEATS[i], float(pi.importances_mean[nb + i])) for i in range(len(NEW_NEWS_FEATS))]
    imps.sort(key=lambda x: x[1], reverse=True)
    sel8 = [n for n, v in imps if v > 0][:8]
    if len(sel8) < 8:
        sel8 = [n for n, _ in imps[:8]]
    return sel8

def date_block_bootstrap(dates_arr, y_true, probs_dict, base_key, block_len, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    uniq_dates = np.array(sorted(np.unique(dates_arr)))
    T = len(uniq_dates)
    date_to_idx = {}
    for idx, d in enumerate(dates_arr):
        date_to_idx.setdefault(d, []).append(idx)
    date_to_idx = {d: np.array(v, dtype=np.int64) for d, v in date_to_idx.items()}
    n_blocks = int(np.ceil(T / block_len))
    max_start = max(1, T - block_len + 1)

    keys = list(probs_dict.keys())
    preds_dict = {k: np.argmax(p, axis=1) for k, p in probs_dict.items()}
    diffs_acc = {k: [] for k in keys if k != base_key}
    diffs_f1 = {k: [] for k, p in probs_dict.items() if k != base_key}
    for _ in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        sampled_dates = np.concatenate([uniq_dates[s : s + block_len] for s in starts])[:T]
        row_idx = np.concatenate([date_to_idx[d] for d in sampled_dates])
        yb = y_true[row_idx]
        bp = preds_dict[base_key][row_idx]
        ba, bf1 = float(np.mean(bp == yb)), float(f1_score(yb, bp, average="macro"))
        for k in keys:
            if k == base_key:
                continue
            kp = preds_dict[k][row_idx]
            diffs_acc[k].append(float(np.mean(kp == yb)) - ba)
            diffs_f1[k].append(float(f1_score(yb, kp, average="macro")) - bf1)
    res = {}
    for k in diffs_acc:
        da, df1 = np.array(diffs_acc[k]), np.array(diffs_f1[k])
        res[k] = {
            "diff_acc_mean": round(float(da.mean()), 4),
            "diff_acc_ci95": [round(float(np.percentile(da, 2.5)), 4), round(float(np.percentile(da, 97.5)), 4)],
            "p_acc_gt_0": round(float(np.mean(da > 0)), 4),
            "diff_f1_mean": round(float(df1.mean()), 4),
            "diff_f1_ci95": [round(float(np.percentile(df1, 2.5)), 4), round(float(np.percentile(df1, 97.5)), 4)],
            "p_f1_gt_0": round(float(np.mean(df1 > 0)), 4),
        }
    return res

out = {"horizons": {}}
npz_prev = np.load(SCRATCH / "wf_fold_predictions.npz")

for h in (5, 10, 20):
    sub = panel.dropna(subset=[f"fwd_{h}d", f"end_{h}d"]).copy()
    r = sub[f"fwd_{h}d"].to_numpy()
    if h == 5:
        sub["y"] = np.where(r > 0.02, 2, np.where(r < -0.02, 0, 1))
        n_classes = 3
    elif h == 10:
        sub["y"] = np.where(r > 0.025, 2, np.where(r < -0.025, 0, 1))
        n_classes = 3
    else:
        sub["y"] = np.where(r > 0.0, 1, 0)
        n_classes = 2

    h_res = {"rolling_windows": {}, "sector_context": {}}
    pooled_y = []
    pooled_dates = []
    sec_pooled_probs = {"T_Sec": [], "T_F_Sec": [], "T_SN_Sec": []}
    roll_pooled_probs = {}

    for f_id, tr_end_yr, cal_yr, ev_yr in FOLDS:
        d_tr = sorted(sub[sub["yr"] == tr_end_yr]["trading_date"].unique())
        d_cal = sorted(sub[sub["yr"] == cal_yr]["trading_date"].unique())
        purge_tr = set(d_tr[-h:]) if len(d_tr) >= h else set()
        purge_cal = set(d_cal[-h:]) if len(d_cal) >= h else set()

        cal = sub[(sub["yr"] == cal_yr) & (~sub["trading_date"].isin(purge_cal)) & (sub[f"end_{h}d"] < pd.Timestamp(f"{ev_yr}-01-01"))]
        ev = sub[sub["yr"] == ev_yr]
        y_cal, y_ev = cal["y"].to_numpy(), ev["y"].to_numpy()
        pooled_y.append(y_ev)
        pooled_dates.append(ev["trading_date"].to_numpy())

        # A. Sector Context on Expanding Window
        tr_exp = sub[(sub["yr"] <= tr_end_yr) & (~sub["trading_date"].isin(purge_tr)) & (sub[f"end_{h}d"] < pd.Timestamp(f"{cal_yr}-01-01"))]
        prep_exp = StrictTrainPreprocessor(SUP_FEATS).fit(tr_exp[SUP_FEATS])
        X_tr_e, X_cal_e, X_ev_e = prep_exp.transform(tr_exp[SUP_FEATS]), prep_exp.transform(cal[SUP_FEATS]), prep_exp.transform(ev[SUP_FEATS])
        y_tr_e = tr_exp["y"].to_numpy()

        for sname, fcols in [("T_Sec", TECH_FEATS + SEC_10), ("T_F_Sec", TECH_FEATS + FUND_FEATS + SEC_10), ("T_SN_Sec", TECH_FEATS + NEWS_SENT + SEC_10)]:
            idx = [FEAT_IDX[c] for c in fcols]
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42).fit(X_tr_e[:, idx], y_tr_e)
            t_opt = fit_temperature(np.log(np.clip(clf.predict_proba(X_cal_e[:, idx]), 1e-12, 1.0)), y_cal)
            p_cal = apply_temp(clf.predict_proba(X_cal_e[:, idx]), t_opt)
            p_ev = apply_temp(clf.predict_proba(X_ev_e[:, idx]), t_opt)
            h_res["sector_context"].setdefault(sname, {"k": len(idx), "folds": {}})
            h_res["sector_context"][sname]["folds"][f"fold{f_id}_{ev_yr}"] = {"cal": eval_metrics(y_cal, p_cal, n_classes), "eval": eval_metrics(y_ev, p_ev, n_classes)}
            sec_pooled_probs[sname].append(p_ev)
            print(f"[{h:2d}D F{f_id}] {sname:10s} | Cal={h_res['sector_context'][sname]['folds'][f'fold{f_id}_{ev_yr}']['cal']['acc']:.4f} | Eval={h_res['sector_context'][sname]['folds'][f'fold{f_id}_{ev_yr}']['eval']['acc']:.4f}", flush=True)

        # B. Rolling Windows (2Y and 3Y)
        for win_yrs in (2, 3):
            tr_start_yr = tr_end_yr - win_yrs + 1
            wname = f"roll_{win_yrs}y"
            tr_r = sub[(sub["yr"] >= tr_start_yr) & (sub["yr"] <= tr_end_yr) & (~sub["trading_date"].isin(purge_tr)) & (sub[f"end_{h}d"] < pd.Timestamp(f"{cal_yr}-01-01"))]
            rn8_r = select_rn_window(sub, tr_start_yr, tr_end_yr, h)
            prep_r = StrictTrainPreprocessor(SUP_FEATS).fit(tr_r[SUP_FEATS])
            X_tr_r, X_cal_r, X_ev_r = prep_r.transform(tr_r[SUP_FEATS]), prep_r.transform(cal[SUP_FEATS]), prep_r.transform(ev[SUP_FEATS])
            y_tr_r = tr_r["y"].to_numpy()

            for cname, fcols in [("T", TECH_FEATS), ("T_F", TECH_FEATS + FUND_FEATS), ("T_N", TECH_FEATS + NEW_NEWS_FEATS), ("T_SN", TECH_FEATS + NEWS_SENT), ("T_RN8", TECH_FEATS + rn8_r)]:
                key = f"{wname}__{cname}"
                idx = [FEAT_IDX[c] for c in fcols]
                clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42).fit(X_tr_r[:, idx], y_tr_r)
                t_opt = fit_temperature(np.log(np.clip(clf.predict_proba(X_cal_r[:, idx]), 1e-12, 1.0)), y_cal)
                p_cal = apply_temp(clf.predict_proba(X_cal_r[:, idx]), t_opt)
                p_ev = apply_temp(clf.predict_proba(X_ev_r[:, idx]), t_opt)
                h_res["rolling_windows"].setdefault(key, {"k": len(idx), "n_tr_folds": [], "folds": {}})
                h_res["rolling_windows"][key]["n_tr_folds"].append(int(len(tr_r)))
                h_res["rolling_windows"][key]["folds"][f"fold{f_id}_{ev_yr}"] = {"cal": eval_metrics(y_cal, p_cal, n_classes), "eval": eval_metrics(y_ev, p_ev, n_classes)}
                roll_pooled_probs.setdefault(key, []).append(p_ev)
                print(f"[{h:2d}D F{f_id}] {key:16s} | Cal={h_res['rolling_windows'][key]['folds'][f'fold{f_id}_{ev_yr}']['cal']['acc']:.4f} | Eval={h_res['rolling_windows'][key]['folds'][f'fold{f_id}_{ev_yr}']['eval']['acc']:.4f}", flush=True)

    y_pool = np.concatenate(pooled_y)
    d_pool = np.concatenate(pooled_dates)
    p_e01_pool = np.vstack([npz_prev[f"{h}d_E01_T_f{f_id}_ev"] for f_id, _, _, _ in FOLDS])

    # Pooled summaries & bootstrap vs E01_T (expanding)
    sec_dict = {"E01_T_exp": p_e01_pool}
    for sname, plist in sec_pooled_probs.items():
        pp = np.vstack(plist)
        sec_dict[sname] = pp
        pm = eval_metrics(y_pool, pp, n_classes)
        ann = [h_res["sector_context"][sname]["folds"][f"fold{f_id}_{ev_yr}"]["eval"]["acc"] for f_id, _, _, ev_yr in FOLDS]
        pm["mean_annual_acc"], pm["std_annual_acc"], pm["worst_year_acc"] = round(float(np.mean(ann)), 4), round(float(np.std(ann, ddof=1)), 4), round(float(np.min(ann)), 4)
        h_res["sector_context"][sname]["pooled"] = pm
    h_res["sector_bootstrap_vs_E01_T"] = date_block_bootstrap(d_pool, y_pool, sec_dict, "E01_T_exp", block_len=h, n_boot=1000, seed=42)

    roll_dict = {"E01_T_exp": p_e01_pool}
    for rkey, plist in roll_pooled_probs.items():
        pp = np.vstack(plist)
        roll_dict[rkey] = pp
        pm = eval_metrics(y_pool, pp, n_classes)
        ann = [h_res["rolling_windows"][rkey]["folds"][f"fold{f_id}_{ev_yr}"]["eval"]["acc"] for f_id, _, _, ev_yr in FOLDS]
        cals = [h_res["rolling_windows"][rkey]["folds"][f"fold{f_id}_{ev_yr}"]["cal"]["acc"] for f_id, _, _, ev_yr in FOLDS]
        pm["mean_cal_acc"] = round(float(np.mean(cals)), 4)
        pm["mean_annual_acc"], pm["std_annual_acc"], pm["worst_year_acc"] = round(float(np.mean(ann)), 4), round(float(np.std(ann, ddof=1)), 4), round(float(np.min(ann)), 4)
        h_res["rolling_windows"][rkey]["pooled"] = pm
    h_res["rolling_bootstrap_vs_E01_T"] = date_block_bootstrap(d_pool, y_pool, roll_dict, "E01_T_exp", block_len=h, n_boot=1000, seed=42)

    out["horizons"][f"{h}d"] = h_res

OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"\nCompleted focused rolling + sector tests in {(time.time() - t0)/60:.1f} min. Saved to {OUT_JSON}", flush=True)
