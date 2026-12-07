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
from sklearn.mixture import GaussianMixture

sys.path.insert(0, r"c:\Users\FastComputer\Downloads\psx prototype\PSX-prototype-")
from investopak_fusion_research.preprocessor import StrictTrainPreprocessor
from investopak_fusion_research.train_purged_v3_models import (
    DATA_DIR,
    FUND_FEATS,
    TECH_FEATS,
    apply_temp,
    compute_brier,
    compute_ece,
    fit_temperature,
)

SCRATCH = Path(r"C:\Users\FastComputer\.gemini\antigravity\brain\39e19d09-0fd8-42d2-838e-da00c7ef80da\scratch")
CACHE_PARQUET = SCRATCH / "cached_wf_panel.parquet"
OUT_JSON = SCRATCH / "exp_walkforward_fusion_results.json"
PRED_CACHE = SCRATCH / "wf_fold_predictions.npz"

t0 = time.time()

# -------------------------------------------------------------------------
# 1. Load / Cache Merged Panel
# -------------------------------------------------------------------------
if CACHE_PARQUET.exists():
    print("Loading cached panel:", CACHE_PARQUET, flush=True)
    panel = pd.read_parquet(CACHE_PARQUET)
    panel["trading_date"] = pd.to_datetime(panel["trading_date"])
    for h in (5, 10, 20):
        panel[f"end_{h}d"] = pd.to_datetime(panel[f"end_{h}d"])
    NEW_NEWS_FEATS = [c for c in panel.columns if c.startswith("news_")]
else:
    print("Building and caching merged panel...", flush=True)
    df_a = pd.read_parquet(DATA_DIR / "track_a_technical_panel.parquet")
    df_b = pd.read_parquet(DATA_DIR / "track_b_fundamental_panel.parquet")
    df_c = pd.read_parquet(DATA_DIR / "track_c_news_panel_v2.parquet")
    for d in (df_a, df_b, df_c):
        if "symbol" not in d.columns:
            for cc in ("effective_ticker", "canonical_ticker", "ticker"):
                if cc in d.columns:
                    d.rename(columns={cc: "symbol"}, inplace=True)
                    break
        d["trading_date"] = pd.to_datetime(d["trading_date"])
    fund_only = [c for c in FUND_FEATS if c in df_b.columns and c not in df_a.columns]
    panel = df_a.merge(df_b[["symbol", "trading_date"] + fund_only], on=["symbol", "trading_date"], how="left")
    NEW_NEWS_FEATS = [c for c in df_c.columns if c.startswith("news_")]
    panel = panel.merge(df_c[["symbol", "trading_date"] + NEW_NEWS_FEATS], on=["symbol", "trading_date"], how="left")
    panel = panel.sort_values(["symbol", "trading_date"]).reset_index(drop=True)
    panel["yr"] = panel["trading_date"].dt.year
    for h in (5, 10, 20):
        panel[f"fwd_{h}d"] = panel.groupby("symbol")["close"].shift(-h) / panel["close"] - 1.0
        panel[f"end_{h}d"] = panel.groupby("symbol")["trading_date"].shift(-h)
    panel.to_parquet(CACHE_PARQUET, index=False)
    print(f"Cached panel ({len(panel)} rows) in {time.time() - t0:.1f}s", flush=True)

NEWS_SENT = [c for c in NEW_NEWS_FEATS if any(k in c for k in ("_sent_", "_pos_share_", "_neg_share_"))]
assert len(TECH_FEATS) == 52 and len(FUND_FEATS) == 12 and len(NEW_NEWS_FEATS) == 52 and len(NEWS_SENT) == 21

# -------------------------------------------------------------------------
# 2. Causal 3-State Gaussian HMM helper (fit strictly <= train_end_yr)
# -------------------------------------------------------------------------
kse_daily_base = (
    panel[["trading_date", "kse100_ret_1d", "mkt_kse100_vol_20d"]]
    .drop_duplicates("trading_date")
    .sort_values("trading_date")
    .reset_index(drop=True)
)

def mvn_pdf(x, mu, cov):
    d = len(mu)
    diff = x - mu
    inv = np.linalg.inv(cov + 1e-6 * np.eye(d))
    det = np.linalg.det(cov + 1e-6 * np.eye(d))
    return float(np.exp(-0.5 * diff @ inv @ diff) / np.sqrt(((2 * np.pi) ** d) * max(det, 1e-12)))

def compute_causal_hmm_for_cutoff(train_end_yr: int) -> pd.DataFrame:
    kd = kse_daily_base.copy()
    kd_tr = kd[kd["trading_date"].dt.year <= train_end_yr].dropna()
    X_tr = kd_tr[["kse100_ret_1d", "mkt_kse100_vol_20d"]].to_numpy(dtype=np.float64)
    gmm = GaussianMixture(n_components=3, covariance_type="full", random_state=42).fit(X_tr)
    ord_s = np.argsort(gmm.means_[:, 0])
    means_s, covs_s = gmm.means_[ord_s], gmm.covariances_[ord_s]
    tr_s = np.array([np.where(ord_s == s)[0][0] for s in gmm.predict(X_tr)])
    A = np.full((3, 3), 1e-3)
    for t in range(len(tr_s) - 1):
        A[tr_s[t], tr_s[t + 1]] += 1.0
    A /= A.sum(axis=1, keepdims=True)
    alpha = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])
    hp = np.zeros((len(kd), 3), dtype=np.float32)
    for t, row in kd.iterrows():
        r1, v20 = row["kse100_ret_1d"], row["mkt_kse100_vol_20d"]
        if pd.isna(r1) or pd.isna(v20):
            hp[t] = alpha
            continue
        pa = alpha @ A
        lik = np.array([mvn_pdf(np.array([r1, v20]), means_s[k], covs_s[k]) for k in range(3)])
        post = pa * np.maximum(lik, 1e-12)
        alpha = post / post.sum()
        hp[t] = alpha
    kd["hmm_p_bear"], kd["hmm_p_sideways"], kd["hmm_p_bull"] = hp[:, 0], hp[:, 1], hp[:, 2]
    return kd[["trading_date", "hmm_p_bear", "hmm_p_sideways", "hmm_p_bull"]]

CAUSAL_HMM = ["hmm_p_bear", "hmm_p_sideways", "hmm_p_bull"]
HMM_BY_FOLD = {
    1: compute_causal_hmm_for_cutoff(2022),
    2: compute_causal_hmm_for_cutoff(2023),
    3: compute_causal_hmm_for_cutoff(2024),
}

# -------------------------------------------------------------------------
# 3. Evaluation & Helper Functions
# -------------------------------------------------------------------------
def eval_metrics(y_true, probs, n_classes, df_meta=None):
    preds = np.argmax(probs, axis=1)
    auc = roc_auc_score(y_true, probs[:, 1]) if n_classes == 2 else roc_auc_score(y_true, probs, multi_class="ovr")
    ece, _ = compute_ece(y_true, probs)
    out = {
        "n": int(len(y_true)),
        "acc": round(float(accuracy_score(y_true, preds)), 4),
        "bal_acc": round(float(balanced_accuracy_score(y_true, preds)), 4),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro")), 4),
        "auc_roc": round(float(auc), 4),
        "log_loss": round(float(log_loss(y_true, probs, labels=list(range(n_classes)))), 4),
        "brier": round(compute_brier(y_true, probs, n_classes), 4),
        "ece": round(float(ece), 4),
        "class_dist": {str(c): int((y_true == c).sum()) for c in range(n_classes)},
    }
    if df_meta is not None:
        out["n_stocks"] = int(df_meta["symbol"].nunique())
        out["n_days"] = int(df_meta["trading_date"].nunique())
    return out

def select_rn_internal(sub_df, tr_end_yr, h, base_feats, news_feats, top_k=8):
    """Select RN strictly inside training period via internal chronological validation (yr == tr_end_yr)."""
    d_inner = sorted(sub_df[sub_df["yr"] == tr_end_yr - 1]["trading_date"].unique())
    d_val = sorted(sub_df[sub_df["yr"] == tr_end_yr]["trading_date"].unique())
    p_inner = set(d_inner[-h:]) if len(d_inner) >= h else set()
    p_val = set(d_val[-h:]) if len(d_val) >= h else set()

    tr_in = sub_df[(sub_df["yr"] < tr_end_yr) & (~sub_df["trading_date"].isin(p_inner)) & (sub_df[f"end_{h}d"] < pd.Timestamp(f"{tr_end_yr}-01-01"))]
    va_in = sub_df[(sub_df["yr"] == tr_end_yr) & (~sub_df["trading_date"].isin(p_val)) & (sub_df[f"end_{h}d"] < pd.Timestamp(f"{tr_end_yr + 1}-01-01"))]

    fcols = base_feats + news_feats
    prep = StrictTrainPreprocessor(fcols)
    prep.fit(tr_in[fcols])
    X_tr = prep.transform(tr_in[fcols])
    X_va = prep.transform(va_in[fcols])
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42)
    clf.fit(X_tr, tr_in["y"].to_numpy())
    pi = permutation_importance(clf, X_va, va_in["y"].to_numpy(), scoring="neg_log_loss", n_repeats=3, random_state=42, n_jobs=-1)
    nb = len(base_feats)
    imps = [(news_feats[i], float(pi.importances_mean[nb + i])) for i in range(len(news_feats))]
    imps.sort(key=lambda x: x[1], reverse=True)
    sel8 = [n for n, v in imps if v > 0][:top_k]
    if len(sel8) < top_k:
        sel8 = [n for n, _ in imps[:top_k]]
    sel4 = sel8[:4]
    return sel8, sel4, [(n, round(v, 6)) for n, v in imps[:12]]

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
    diffs_f1 = {k: [] for k in keys if k != base_key}
    abs_acc = {k: [] for k in keys}

    for _ in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        sampled_dates = np.concatenate([uniq_dates[s : s + block_len] for s in starts])[:T]
        row_idx = np.concatenate([date_to_idx[d] for d in sampled_dates])
        yb = y_true[row_idx]
        bp = preds_dict[base_key][row_idx]
        ba = float(np.mean(bp == yb))
        bf1 = float(f1_score(yb, bp, average="macro"))
        abs_acc[base_key].append(ba)
        for k in keys:
            if k == base_key:
                continue
            kp = preds_dict[k][row_idx]
            ka = float(np.mean(kp == yb))
            kf1 = float(f1_score(yb, kp, average="macro"))
            abs_acc[k].append(ka)
            diffs_acc[k].append(ka - ba)
            diffs_f1[k].append(kf1 - bf1)

    res = {}
    for k in keys:
        arr = np.array(abs_acc[k])
        entry = {
            "acc_mean": round(float(arr.mean()), 4),
            "acc_ci95": [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)],
        }
        if k != base_key:
            da, df1 = np.array(diffs_acc[k]), np.array(diffs_f1[k])
            entry["diff_acc_mean"] = round(float(da.mean()), 4)
            entry["diff_acc_ci95"] = [round(float(np.percentile(da, 2.5)), 4), round(float(np.percentile(da, 97.5)), 4)]
            entry["p_acc_gt_0"] = round(float(np.mean(da > 0)), 4)
            entry["diff_f1_mean"] = round(float(df1.mean()), 4)
            entry["diff_f1_ci95"] = [round(float(np.percentile(df1, 2.5)), 4), round(float(np.percentile(df1, 97.5)), 4)]
            entry["p_f1_gt_0"] = round(float(np.mean(df1 > 0)), 4)
        res[k] = entry
    return res

def eval_at_threshold(y_true, probs, n_classes, thr):
    max_p = probs.max(axis=1)
    preds = np.argmax(probs, axis=1)
    keep = max_p >= thr
    n_acc = int(keep.sum())
    n_abs = int(len(y_true) - n_acc)
    cov = round(float(keep.mean()), 4)
    cls_cov = [round(float((keep & (y_true == c)).sum() / max((y_true == c).sum(), 1)), 4) for c in range(n_classes)]
    if n_acc > 0 and len(np.unique(y_true[keep])) == n_classes:
        ece, _ = compute_ece(y_true[keep], probs[keep])
        return {
            "thr": round(float(thr), 4),
            "acc": round(float(accuracy_score(y_true[keep], preds[keep])), 4),
            "bal_acc": round(float(balanced_accuracy_score(y_true[keep], preds[keep])), 4),
            "macro_f1": round(float(f1_score(y_true[keep], preds[keep], average="macro")), 4),
            "ece": round(float(ece), 4),
            "brier": round(compute_brier(y_true[keep], probs[keep], n_classes), 4),
            "log_loss": round(float(log_loss(y_true[keep], probs[keep], labels=list(range(n_classes)))), 4),
            "coverage": cov,
            "n_accepted": n_acc,
            "n_abstained": n_abs,
            "class_coverage": cls_cov,
        }
    return {
        "thr": round(float(thr), 4),
        "acc": round(float(accuracy_score(y_true[keep], preds[keep])), 4) if n_acc > 0 else None,
        "coverage": cov,
        "n_accepted": n_acc,
        "n_abstained": n_abs,
        "class_coverage": cls_cov,
    }

def cal_matched_threshold(cal_probs, target_cov):
    """Find frozen threshold on calibration probabilities matching target coverage."""
    if target_cov >= 0.999:
        return 0.0
    max_p = cal_probs.max(axis=1)
    return float(np.quantile(max_p, 1.0 - target_cov))

# -------------------------------------------------------------------------
# 4. Main Expanding-Window Walk-Forward Loop
# -------------------------------------------------------------------------
FOLDS = [
    (1, 2022, 2023, 2024),
    (2, 2023, 2024, 2025),
    (3, 2024, 2025, 2026),
]
SUP_FEATS = TECH_FEATS + FUND_FEATS + NEW_NEWS_FEATS + CAUSAL_HMM
FEAT_IDX = {c: i for i, c in enumerate(SUP_FEATS)}

out = {"folds": FOLDS, "horizons": {}}
saved_preds = {}

for h in (5, 10, 20):
    sub_base = panel.dropna(subset=[f"fwd_{h}d", f"end_{h}d"]).copy()
    r = sub_base[f"fwd_{h}d"].to_numpy()
    if h == 5:
        sub_base["y"] = np.where(r > 0.02, 2, np.where(r < -0.02, 0, 1))
        n_classes = 3
    elif h == 10:
        sub_base["y"] = np.where(r > 0.025, 2, np.where(r < -0.025, 0, 1))
        n_classes = 3
    else:
        sub_base["y"] = np.where(r > 0.0, 1, 0)
        n_classes = 2

    h_res = {
        "fold_rn_selection": {},
        "fold_baselines": {},
        "models": {},
        "pooled": {},
        "selective_prediction": {},
    }

    pooled_probs = {}
    pooled_cal_probs = {}
    pooled_y = []
    pooled_dates = []

    for f_id, tr_end_yr, cal_yr, ev_yr in FOLDS:
        # Merge fold-specific strictly causal HMM
        sub = sub_base.merge(HMM_BY_FOLD[f_id], on="trading_date", how="left")
        d_tr = sorted(sub[sub["yr"] == tr_end_yr]["trading_date"].unique())
        d_cal = sorted(sub[sub["yr"] == cal_yr]["trading_date"].unique())
        purge_tr = set(d_tr[-h:]) if len(d_tr) >= h else set()
        purge_cal = set(d_cal[-h:]) if len(d_cal) >= h else set()

        tr = sub[(sub["yr"] <= tr_end_yr) & (~sub["trading_date"].isin(purge_tr)) & (sub[f"end_{h}d"] < pd.Timestamp(f"{cal_yr}-01-01"))]
        cal = sub[(sub["yr"] == cal_yr) & (~sub["trading_date"].isin(purge_cal)) & (sub[f"end_{h}d"] < pd.Timestamp(f"{ev_yr}-01-01"))]
        ev = sub[sub["yr"] == ev_yr]

        y_tr, y_cal, y_ev = tr["y"].to_numpy(), cal["y"].to_numpy(), ev["y"].to_numpy()
        pooled_y.append(y_ev)
        pooled_dates.append(ev["trading_date"].to_numpy())

        # Baselines
        maj_cls = int(pd.Series(y_tr).value_counts().idxmax())
        maj_preds = np.full(len(y_ev), maj_cls)
        if h == 5:
            dir_preds = np.where(ev["ret_5d"].fillna(0) > 0.02, 2, np.where(ev["ret_5d"].fillna(0) < -0.02, 0, 1))
        elif h == 10:
            dir_preds = np.where(ev["ret_10d"].fillna(0) > 0.025, 2, np.where(ev["ret_10d"].fillna(0) < -0.025, 0, 1))
        else:
            dir_preds = np.where(ev["ret_20d"].fillna(0) > 0.0, 1, 0)

        h_res["fold_baselines"][f"fold{f_id}_{ev_yr}"] = {
            "n_tr": int(len(tr)), "n_cal": int(len(cal)), "n_ev": int(len(ev)),
            "n_stocks": int(ev["symbol"].nunique()), "n_days": int(ev["trading_date"].nunique()),
            "class_dist_ev": {str(c): int((y_ev == c).sum()) for c in range(n_classes)},
            "majority_class": {
                "class": maj_cls,
                "acc": round(float(accuracy_score(y_ev, maj_preds)), 4),
                "bal_acc": round(float(balanced_accuracy_score(y_ev, maj_preds)), 4),
                "macro_f1": round(float(f1_score(y_ev, maj_preds, average="macro")), 4),
            },
            "directional_momentum": {
                "acc": round(float(accuracy_score(y_ev, dir_preds)), 4),
                "bal_acc": round(float(balanced_accuracy_score(y_ev, dir_preds)), 4),
                "macro_f1": round(float(f1_score(y_ev, dir_preds, average="macro")), 4),
            },
        }

        # Step 4: Internal chronological RN selection inside training period
        rn8, rn4, imps = select_rn_internal(sub, tr_end_yr, h, TECH_FEATS, NEW_NEWS_FEATS, top_k=8)
        h_res["fold_rn_selection"][f"fold{f_id}_{ev_yr}"] = {"rn8": rn8, "rn4": rn4, "top12_imps": imps}
        print(f"[{h:2d}D F{f_id} {ev_yr}] tr={len(tr)} cal={len(cal)} ev={len(ev)} | RN8={rn8}", flush=True)

        # Preprocess superset once per fold
        prep = StrictTrainPreprocessor(SUP_FEATS)
        prep.fit(tr[SUP_FEATS])
        X_tr_all = prep.transform(tr[SUP_FEATS])
        X_cal_all = prep.transform(cal[SUP_FEATS])
        X_ev_all = prep.transform(ev[SUP_FEATS])

        configs = [
            ("E01_T", TECH_FEATS),
            ("E02_T_F", TECH_FEATS + FUND_FEATS),
            ("E03_T_N", TECH_FEATS + NEW_NEWS_FEATS),
            ("E04_T_RN8", TECH_FEATS + rn8),
            ("E04b_T_RN4", TECH_FEATS + rn4),
            ("E05_T_SN", TECH_FEATS + NEWS_SENT),
            ("E06_T_N_F", TECH_FEATS + NEW_NEWS_FEATS + FUND_FEATS),
            ("E07_T_RN_F", TECH_FEATS + rn8 + FUND_FEATS),
            ("E08_T_SN_F", TECH_FEATS + NEWS_SENT + FUND_FEATS),
            ("E09_T_H", TECH_FEATS + CAUSAL_HMM),
            ("E10_T_F_H", TECH_FEATS + FUND_FEATS + CAUSAL_HMM),
            ("E11_T_N_F_H", TECH_FEATS + NEW_NEWS_FEATS + FUND_FEATS + CAUSAL_HMM),
            ("E12_T_RN_F_H", TECH_FEATS + rn8 + FUND_FEATS + CAUSAL_HMM),
            ("E13_T_SN_F_H", TECH_FEATS + NEWS_SENT + FUND_FEATS + CAUSAL_HMM),
        ]

        for cname, fcols in configs:
            idx = [FEAT_IDX[c] for c in dict.fromkeys(fcols)]
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42)
            clf.fit(X_tr_all[:, idx], y_tr)
            p_cal_raw = clf.predict_proba(X_cal_all[:, idx])
            t_opt = fit_temperature(np.log(np.clip(p_cal_raw, 1e-12, 1.0)), y_cal)
            p_cal = apply_temp(p_cal_raw, t_opt)
            p_ev = apply_temp(clf.predict_proba(X_ev_all[:, idx]), t_opt)

            m_ev = eval_metrics(y_ev, p_ev, n_classes, ev)
            m_cal = eval_metrics(y_cal, p_cal, n_classes, cal)
            h_res["models"].setdefault(cname, {"k": len(idx), "folds": {}})
            h_res["models"][cname]["folds"][f"fold{f_id}_{ev_yr}"] = {
                "temp": round(float(t_opt), 4),
                "cal": m_cal,
                "eval": m_ev,
            }
            pooled_probs.setdefault(cname, []).append(p_ev)
            pooled_cal_probs.setdefault(cname, []).append(p_cal)
            saved_preds[f"{h}d_{cname}_f{f_id}_ev"] = p_ev
            print(
                f"  [{h:2d}D F{f_id}] {cname:14s} (k={len(idx):3d}) | Cal={m_cal['acc']:.4f} | "
                f"Eval={m_ev['acc']:.4f} Bal={m_ev['bal_acc']:.4f} F1={m_ev['macro_f1']:.4f} AUC={m_ev['auc_roc']:.4f} LL={m_ev['log_loss']:.4f}",
                flush=True,
            )

    # Pooled walk-forward & stability stats
    y_pool = np.concatenate(pooled_y)
    dates_pool = np.concatenate(pooled_dates)
    saved_preds[f"{h}d_y_pool"] = y_pool
    saved_preds[f"{h}d_dates_pool"] = dates_pool

    # RN stability across 3 folds
    rn_sets = [set(h_res["fold_rn_selection"][f"fold{f_id}_{ev_yr}"]["rn8"]) for f_id, _, _, ev_yr in FOLDS]
    j12 = len(rn_sets[0] & rn_sets[1]) / len(rn_sets[0] | rn_sets[1])
    j23 = len(rn_sets[1] & rn_sets[2]) / len(rn_sets[1] | rn_sets[2])
    j13 = len(rn_sets[0] & rn_sets[2]) / len(rn_sets[0] | rn_sets[2])
    h_res["rn_jaccard_stability"] = {
        "f1_f2": round(j12, 3), "f2_f3": round(j23, 3), "f1_f3": round(j13, 3),
        "mean_jaccard": round((j12 + j23 + j13) / 3.0, 3),
        "common_all_3_folds": sorted(list(rn_sets[0] & rn_sets[1] & rn_sets[2])),
    }

    pooled_p_dict = {k: np.vstack(v) for k, v in pooled_probs.items()}
    for cname, p_pool in pooled_p_dict.items():
        pm = eval_metrics(y_pool, p_pool, n_classes)
        ann_accs = [h_res["models"][cname]["folds"][f"fold{f_id}_{ev_yr}"]["eval"]["acc"] for f_id, _, _, ev_yr in FOLDS]
        pm["mean_annual_acc"] = round(float(np.mean(ann_accs)), 4)
        pm["std_annual_acc"] = round(float(np.std(ann_accs, ddof=1)), 4)
        pm["worst_year_acc"] = round(float(np.min(ann_accs)), 4)
        h_res["pooled"][cname] = pm

    # Date-block bootstrap (B=1000, block_len=h) on pooled walk-forward predictions
    h_res["bootstrap_vs_E01_T"] = date_block_bootstrap(dates_pool, y_pool, pooled_p_dict, "E01_T", block_len=h, n_boot=1000, seed=42)
    f_models = {k: v for k, v in pooled_p_dict.items() if "_F" in k}
    h_res["bootstrap_vs_E02_T_F"] = date_block_bootstrap(dates_pool, y_pool, f_models, "E02_T_F", block_len=h, n_boot=1000, seed=42)

    # Step 6: Selective prediction at Cal-frozen thresholds matching ~100%, 50%, 30%, 20%, 10% coverage
    sel_candidates = ["E01_T", "E02_T_F", "E04_T_RN8", "E05_T_SN", "E07_T_RN_F", "E08_T_SN_F", "E09_T_H", "E10_T_F_H", "E12_T_RN_F_H", "E13_T_SN_F_H"]
    for cname in sel_candidates:
        sel_entry = {"by_fold_frozen_cal": {}, "pooled_cal_matched": {}}
        # Per fold frozen Cal threshold -> Eval
        for f_idx, (f_id, _, _, ev_yr) in enumerate(FOLDS):
            p_cal_f = pooled_cal_probs[cname][f_idx]
            p_ev_f = pooled_probs[cname][f_idx]
            y_ev_f = pooled_y[f_idx]
            fold_covs = {}
            for tc in (1.00, 0.50, 0.30, 0.20, 0.10):
                thr_f = cal_matched_threshold(p_cal_f, tc)
                fold_covs[f"target_{int(tc*100)}pct"] = eval_at_threshold(y_ev_f, p_ev_f, n_classes, thr_f)
            sel_entry["by_fold_frozen_cal"][f"fold{f_id}_{ev_yr}"] = fold_covs
        # Pooled Cal-matched threshold
        p_cal_all = np.vstack(pooled_cal_probs[cname])
        p_ev_all = pooled_p_dict[cname]
        for tc in (1.00, 0.50, 0.30, 0.20, 0.10):
            thr_p = cal_matched_threshold(p_cal_all, tc)
            sel_entry["pooled_cal_matched"][f"target_{int(tc*100)}pct"] = eval_at_threshold(y_pool, p_ev_all, n_classes, thr_p)
        h_res["selective_prediction"][cname] = sel_entry

    out["horizons"][f"{h}d"] = h_res

OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
np.savez_compressed(PRED_CACHE, **saved_preds)
print(f"\nCompleted 3-fold walk-forward fusion in {(time.time() - t0)/60:.1f} min. Saved to {OUT_JSON}", flush=True)
