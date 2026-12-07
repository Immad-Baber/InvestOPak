import json
import sys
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
OUT_JSON = SCRATCH / "exp_targeted_news_validation_results.json"

# Load panels
df_a = pd.read_parquet(DATA_DIR / "track_a_technical_panel.parquet")
df_c_old = pd.read_parquet(DATA_DIR / "track_c_news_panel.parquet")
df_c_new = pd.read_parquet(DATA_DIR / "track_c_news_panel_v2.parquet")
kse_df = pd.read_parquet(DATA_DIR / "market_index_kse100_v2.parquet")
df_b = pd.read_parquet(DATA_DIR / "track_b_fundamental_panel.parquet")

for d in (df_a, df_c_old, df_c_new, df_b):
    if "symbol" not in d.columns:
        for cc in ("effective_ticker", "canonical_ticker", "ticker"):
            if cc in d.columns:
                d.rename(columns={cc: "symbol"}, inplace=True)
                break
    d["trading_date"] = pd.to_datetime(d["trading_date"])
kse_df["trading_date"] = pd.to_datetime(kse_df["trading_date"])

# Merge Fundamentals
fund_only = [c for c in FUND_FEATS if c in df_b.columns and c not in df_a.columns]
panel = df_a.merge(df_b[["symbol", "trading_date"] + fund_only], on=["symbol", "trading_date"], how="left")

# Merge Legacy News (all 30 + exact 11 prod)
old_all_cols = [c for c in df_c_old.columns if c.startswith("news_")]
df_c_old_ren = df_c_old[["symbol", "trading_date"] + old_all_cols].rename(columns={c: f"old_{c}" for c in old_all_cols})
panel = panel.merge(df_c_old_ren, on=["symbol", "trading_date"], how="left")
OLD_NEWS_11_REN = [f"old_{c}" for c in OLD_NEWS_11]
OLD_NEWS_30_REN = [f"old_{c}" for c in old_all_cols]

# Merge Updated News V2 (52 features)
NEW_NEWS_FEATS = [c for c in df_c_new.columns if c.startswith("news_")]
panel = panel.merge(df_c_new[["symbol", "trading_date"] + NEW_NEWS_FEATS], on=["symbol", "trading_date"], how="left")

panel = panel.sort_values(["symbol", "trading_date"]).reset_index(drop=True)
panel["yr"] = panel["trading_date"].dt.year

# KSE-100 causal proxy
kse = kse_df.sort_values("trading_date").reset_index(drop=True)
mom20 = (kse["close"] / kse["close"].shift(20) - 1.0).fillna(0.0)
kse["hmm_regime_bull"] = (mom20 > 0.02).astype(np.float32)
kse["hmm_regime_bear"] = (mom20 < -0.02).astype(np.float32)
kse["hmm_regime_sideways"] = (1.0 - kse["hmm_regime_bull"] - kse["hmm_regime_bear"]).astype(np.float32)
panel = panel.merge(kse[["trading_date"] + HMM_PROXY_FEATS], on="trading_date", how="left")

# Leave-one-out Sector Context (10 features)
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

# Forward targets
for h in (5, 10, 20):
    panel[f"fwd_{h}d"] = panel.groupby("symbol")["close"].shift(-h) / panel["close"] - 1.0
    panel[f"end_{h}d"] = panel.groupby("symbol")["trading_date"].shift(-h)

# Partition NEW_NEWS_FEATS cleanly
NEWS_MKT = [c for c in NEW_NEWS_FEATS if c.startswith("news_mkt_")]       # 16
NEWS_SEC = [c for c in NEW_NEWS_FEATS if c.startswith("news_sec_")]       # 16
NEWS_COMP = [c for c in NEW_NEWS_FEATS if c.startswith("news_comp_")]     # 20
NEWS_EVT = [c for c in NEW_NEWS_FEATS if "_evt_" in c]                    # 4
NEWS_SENT = [
    c for c in NEW_NEWS_FEATS
    if any(k in c for k in ("_sent_", "_pos_share_", "_neg_share_"))
]                                                                         # 21
NEWS_COV_INT = [
    c for c in NEW_NEWS_FEATS
    if any(k in c for k in ("_count_", "_has_news_", "_intensity_", "_novelty_", "_days_since_news"))
]                                                                         # 27
assert len(NEWS_SENT) + len(NEWS_COV_INT) + len(NEWS_EVT) == 52, (len(NEWS_SENT), len(NEWS_COV_INT), len(NEWS_EVT))

all_dates = sorted(panel["trading_date"].unique())
d2023 = [d for d in all_dates if d.year == 2023]
d2024 = [d for d in all_dates if d.year == 2024]

def eval_full(y_true, probs, n_classes):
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

def fit_and_predict(tr_df, cal_df, ev_df, fcols):
    prep = StrictTrainPreprocessor(fcols)
    prep.fit(tr_df[fcols])
    X_tr = prep.transform(tr_df[fcols])
    X_cal = prep.transform(cal_df[fcols])
    X_ev = prep.transform(ev_df[fcols])
    y_tr, y_cal = tr_df["y"].to_numpy(), cal_df["y"].to_numpy()
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42)
    clf.fit(X_tr, y_tr)
    t = fit_temperature(np.log(np.clip(clf.predict_proba(X_cal), 1e-12, 1.0)), y_cal)
    p_cal = apply_temp(clf.predict_proba(X_cal), t)
    p_ev = apply_temp(clf.predict_proba(X_ev), t)
    return clf, prep, p_cal, p_ev, round(float(t), 4)

def select_news_on_cal(tr_df, cal_df, base_feats, news_feats, top_k=8):
    fcols = base_feats + news_feats
    prep = StrictTrainPreprocessor(fcols)
    prep.fit(tr_df[fcols])
    X_tr = prep.transform(tr_df[fcols])
    X_cal = prep.transform(cal_df[fcols])
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42)
    clf.fit(X_tr, tr_df["y"].to_numpy())
    pi = permutation_importance(
        clf, X_cal, cal_df["y"].to_numpy(),
        scoring="neg_log_loss", n_repeats=3, random_state=42, n_jobs=-1
    )
    n_base = len(base_feats)
    imps = [(news_feats[i], float(pi.importances_mean[n_base + i])) for i in range(len(news_feats))]
    imps.sort(key=lambda x: x[1], reverse=True)
    selected = [name for name, val in imps if val > 0][:top_k]
    if not selected:
        selected = [name for name, _ in imps[:top_k]]
    return selected, [(n, round(v, 6)) for n, v in imps[:15]]

def date_block_bootstrap(dates_arr, y_true, probs_dict, base_key, block_len, n_boot=1000, seed=42):
    """Moving date-block bootstrap preserving cross-sectional + temporal overlap."""
    rng = np.random.default_rng(seed)
    uniq_dates = np.array(sorted(np.unique(dates_arr)))
    T = len(uniq_dates)
    # Map each date to row indices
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
        base_p = preds_dict[base_key][row_idx]
        base_acc_v = float(np.mean(base_p == yb))
        base_f1_v = float(f1_score(yb, base_p, average="macro"))
        abs_acc[base_key].append(base_acc_v)
        for k in keys:
            if k == base_key:
                continue
            kp = preds_dict[k][row_idx]
            k_acc_v = float(np.mean(kp == yb))
            k_f1_v = float(f1_score(yb, kp, average="macro"))
            abs_acc[k].append(k_acc_v)
            diffs_acc[k].append(k_acc_v - base_acc_v)
            diffs_f1[k].append(k_f1_v - base_f1_v)

    res = {}
    for k in keys:
        arr = np.array(abs_acc[k])
        entry = {
            "acc_mean": round(float(arr.mean()), 4),
            "acc_ci95": [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)],
        }
        if k != base_key:
            da = np.array(diffs_acc[k])
            df1 = np.array(diffs_f1[k])
            entry["diff_acc_mean"] = round(float(da.mean()), 4)
            entry["diff_acc_ci95"] = [round(float(np.percentile(da, 2.5)), 4), round(float(np.percentile(da, 97.5)), 4)]
            entry["p_acc_gt_0"] = round(float(np.mean(da > 0)), 4)
            entry["diff_f1_mean"] = round(float(df1.mean()), 4)
            entry["diff_f1_ci95"] = [round(float(np.percentile(df1, 2.5)), 4), round(float(np.percentile(df1, 97.5)), 4)]
            entry["p_f1_gt_0"] = round(float(np.mean(df1 > 0)), 4)
        res[k] = entry
    return res

def selective_table(y_true, probs, n_classes):
    max_p = probs.max(axis=1)
    preds = np.argmax(probs, axis=1)
    tbl = {}
    for thr in np.round(np.arange(0.40, 0.91, 0.05), 2):
        keep = max_p >= thr
        n_acc = int(keep.sum())
        n_abs = int(len(y_true) - n_acc)
        cov = round(float(keep.mean()), 4)
        cls_cov = [round(float((keep & (y_true == c)).sum() / max((y_true == c).sum(), 1)), 4) for c in range(n_classes)]
        if n_acc > 0 and len(np.unique(y_true[keep])) == n_classes:
            ece, _ = compute_ece(y_true[keep], probs[keep])
            tbl[str(thr)] = {
                "acc": round(float(accuracy_score(y_true[keep], preds[keep])), 4),
                "bal_acc": round(float(balanced_accuracy_score(y_true[keep], preds[keep])), 4),
                "macro_f1": round(float(f1_score(y_true[keep], preds[keep], average="macro")), 4),
                "log_loss": round(float(log_loss(y_true[keep], probs[keep], labels=list(range(n_classes)))), 4),
                "brier": round(compute_brier(y_true[keep], probs[keep], n_classes), 4),
                "ece": round(float(ece), 4),
                "coverage": cov,
                "n_accepted": n_acc,
                "n_abstained": n_abs,
                "class_coverage": cls_cov,
            }
        else:
            tbl[str(thr)] = {
                "acc": round(float(accuracy_score(y_true[keep], preds[keep])), 4) if n_acc > 0 else None,
                "coverage": cov,
                "n_accepted": n_acc,
                "n_abstained": n_abs,
                "class_coverage": cls_cov,
            }
    return tbl

# Task 4: Investigate post-2026-10-01 20D maturity
post_panel = panel[panel["trading_date"] > pd.Timestamp("2026-10-01")]
post_audit = {
    "track_a_max_date": str(panel["trading_date"].max().date()),
    "post_oct01_unique_dates": int(post_panel["trading_date"].nunique()),
    "post_oct01_total_rows": int(len(post_panel)),
    "matured_rows_after_oct01": {
        "5d": int(post_panel.dropna(subset=["fwd_5d", "end_5d"]).shape[0]),
        "10d": int(post_panel.dropna(subset=["fwd_10d", "end_10d"]).shape[0]),
        "20d": int(post_panel.dropna(subset=["fwd_20d", "end_20d"]).shape[0]),
    },
}
print("Post-Oct01 Audit:", post_audit)

out = {
    "post_oct01_audit": post_audit,
    "feature_partitions": {
        "TECH_FEATS": len(TECH_FEATS),
        "FUND_FEATS": len(FUND_FEATS),
        "OLD_NEWS_11": len(OLD_NEWS_11),
        "OLD_NEWS_30": len(OLD_NEWS_30_REN),
        "NEWS_MKT": len(NEWS_MKT),
        "NEWS_SEC": len(NEWS_SEC),
        "NEWS_COMP": len(NEWS_COMP),
        "NEWS_SENT": len(NEWS_SENT),
        "NEWS_COV_INT": len(NEWS_COV_INT),
        "NEWS_EVT": len(NEWS_EVT),
        "NEW_NEWS_FEATS": len(NEW_NEWS_FEATS),
    },
    "horizons": {},
}

for h in (5, 10, 20):
    purge_2023 = set(d2023[-h:])
    purge_2024 = set(d2024[-h:])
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

    tr = sub[(sub["yr"] <= 2023) & (~sub["trading_date"].isin(purge_2023)) & (sub[f"end_{h}d"] < pd.Timestamp("2024-01-01"))]
    cal = sub[(sub["yr"] == 2024) & (~sub["trading_date"].isin(purge_2024)) & (sub[f"end_{h}d"] < pd.Timestamp("2025-01-01"))]
    ev = sub[(sub["yr"] >= 2025) & (sub["trading_date"] <= pd.Timestamp("2026-10-01"))]

    y_tr, y_cal, y_ev = tr["y"].to_numpy(), cal["y"].to_numpy(), ev["y"].to_numpy()
    print(f"\n=== {h}D === tr={len(tr)}, cal={len(cal)}, ev={len(ev)}")

    # Simple & Majority baselines
    maj_cls = int(pd.Series(y_tr).value_counts().idxmax())
    maj_preds = np.full(len(y_ev), maj_cls)
    if h == 5:
        dir_preds = np.where(ev["ret_5d"].fillna(0) > 0.02, 2, np.where(ev["ret_5d"].fillna(0) < -0.02, 0, 1))
    elif h == 10:
        dir_preds = np.where(ev["ret_10d"].fillna(0) > 0.025, 2, np.where(ev["ret_10d"].fillna(0) < -0.025, 0, 1))
    else:
        dir_preds = np.where(ev["ret_20d"].fillna(0) > 0.0, 1, 0)

    baselines = {
        "majority_class": {
            "class": maj_cls,
            "acc": round(float(accuracy_score(y_ev, maj_preds)), 4),
            "bal_acc": round(float(balanced_accuracy_score(y_ev, maj_preds)), 4),
            "macro_f1": round(float(f1_score(y_ev, maj_preds, average="macro")), 4),
        },
        "simple_directional_momentum": {
            "acc": round(float(accuracy_score(y_ev, dir_preds)), 4),
            "bal_acc": round(float(balanced_accuracy_score(y_ev, dir_preds)), 4),
            "macro_f1": round(float(f1_score(y_ev, dir_preds, average="macro")), 4),
        },
        "class_distribution_ev": {str(c): int((y_ev == c).sum()) for c in range(n_classes)},
    }

    # Select reduced news subset exclusively on <=2024 (tr fit, cal perm importance)
    red_news, top_imps = select_news_on_cal(tr, cal, TECH_FEATS, NEW_NEWS_FEATS, top_k=8)
    print(f"[{h}D] Cal-selected reduced news (k={len(red_news)}):", red_news)

    prod_feats = (
        TECH_FEATS + OLD_NEWS_11_REN if h == 5
        else (TECH_FEATS + OLD_NEWS_11_REN + HMM_PROXY_FEATS if h == 10 else TECH_FEATS + FUND_FEATS + OLD_NEWS_11_REN)
    )

    combos = [
        ("1_tech_only", TECH_FEATS),
        ("2a_tech_legacy_news_11", TECH_FEATS + OLD_NEWS_11_REN),
        ("2b_tech_legacy_news_30", TECH_FEATS + OLD_NEWS_30_REN),
        ("3_tech_news_mkt", TECH_FEATS + NEWS_MKT),
        ("4_tech_news_sec", TECH_FEATS + NEWS_SEC),
        ("5_tech_news_comp", TECH_FEATS + NEWS_COMP),
        ("6_tech_news_sent_only", TECH_FEATS + NEWS_SENT),
        ("7_tech_news_cov_int", TECH_FEATS + NEWS_COV_INT),
        ("8_tech_news_evt_only", TECH_FEATS + NEWS_EVT),
        ("9_tech_news_red_cal", TECH_FEATS + red_news),
        ("10_tech_news_all52", TECH_FEATS + NEW_NEWS_FEATS),
        ("prod_equiv_old_news", prod_feats),
        ("tech_fund", TECH_FEATS + FUND_FEATS),
        ("tech_fund_sec", TECH_FEATS + FUND_FEATS + SEC_10),
    ]
    if h == 20:
        combos.extend([
            ("tf_news_mkt", TECH_FEATS + FUND_FEATS + NEWS_MKT),
            ("tf_news_sec", TECH_FEATS + FUND_FEATS + NEWS_SEC),
            ("tf_news_comp", TECH_FEATS + FUND_FEATS + NEWS_COMP),
            ("tf_news_cov_int", TECH_FEATS + FUND_FEATS + NEWS_COV_INT),
            ("tf_news_sent_only", TECH_FEATS + FUND_FEATS + NEWS_SENT),
            ("tf_news_red_cal", TECH_FEATS + FUND_FEATS + red_news),
            ("tf_news_all52", TECH_FEATS + FUND_FEATS + NEW_NEWS_FEATS),
        ])

    h_res = {
        "n_tr": int(len(tr)), "n_cal": int(len(cal)), "n_ev": int(len(ev)),
        "baselines": baselines,
        "cal_selected_news_feats": red_news,
        "cal_news_perm_importance_top15": top_imps,
        "models": {},
        "selective_prediction": {},
    }

    ev_probs = {}
    cal_probs = {}
    for cname, fcols in combos:
        fcols_u = list(dict.fromkeys(fcols))
        _, _, p_cal, p_ev, temp = fit_and_predict(tr, cal, ev, fcols_u)
        m_cal = eval_full(y_cal, p_cal, n_classes)
        m_ev = eval_full(y_ev, p_ev, n_classes)
        h_res["models"][cname] = {"k": len(fcols_u), "temp": temp, "cal_2024": m_cal, "oos_25_26": m_ev}
        ev_probs[cname] = p_ev
        cal_probs[cname] = p_cal
        print(f"[{h:2d}D] {cname:24s} (k={len(fcols_u):3d}) | Cal={m_cal['acc']:.4f} | OOS={m_ev['acc']:.4f} Bal={m_ev['bal_acc']:.4f} F1={m_ev['macro_f1']:.4f} AUC={m_ev['auc_roc']:.4f} LL={m_ev['log_loss']:.4f}")

    # Task 4: Date-block bootstrap (block_len = h trading days, B = 1000)
    dates_ev = ev["trading_date"].to_numpy()
    h_res["bootstrap_vs_tech_only"] = date_block_bootstrap(dates_ev, y_ev, ev_probs, "1_tech_only", block_len=h, n_boot=1000, seed=42)
    if h == 20:
        tf_keys = {k: v for k, v in ev_probs.items() if k.startswith("tf_") or k in ("tech_fund", "tech_fund_sec", "prod_equiv_old_news")}
        h_res["bootstrap_vs_tech_fund"] = date_block_bootstrap(dates_ev, y_ev, tf_keys, "tech_fund", block_len=h, n_boot=1000, seed=42)

    # Task 3: Selective prediction for key models (select best threshold on 2024 Cal by acc >= baseline+0.05 & cov >= 0.10, plus full grid)
    sel_models = ["prod_equiv_old_news", "1_tech_only", "tech_fund", "tech_fund_sec", "9_tech_news_red_cal"]
    # Also include strongest news candidate on 2024 Cal among 3..8
    best_news_cal = max(["3_tech_news_mkt", "4_tech_news_sec", "5_tech_news_comp", "6_tech_news_sent_only", "7_tech_news_cov_int", "8_tech_news_evt_only"],
                        key=lambda k: h_res["models"][k]["cal_2024"]["acc"])
    if best_news_cal not in sel_models:
        sel_models.append(best_news_cal)
    h_res["best_individual_news_by_cal"] = best_news_cal

    for sm in sel_models:
        cal_tbl = selective_table(y_cal, cal_probs[sm], n_classes)
        ev_tbl = selective_table(y_ev, ev_probs[sm], n_classes)
        h_res["selective_prediction"][sm] = {"cal_2024": cal_tbl, "oos_25_26": ev_tbl}

    out["horizons"][f"{h}d"] = h_res

OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("\nSaved targeted validation results to", OUT_JSON)
