import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.mixture import GaussianMixture

sys.path.insert(0, r"c:\Users\FastComputer\Downloads\psx prototype\PSX-prototype-")
from investopak_fusion_research.preprocessor import StrictTrainPreprocessor
from investopak_fusion_research.train_purged_v3_models import (
    DATA_DIR,
    FUND_FEATS,
    HMM_PROXY_FEATS,
    NEWS_FEATS as OLD_NEWS_FEATS,
    TECH_FEATS,
    apply_temp,
    compute_brier,
    compute_ece,
    fit_temperature,
)

SCRATCH = Path(r"C:\Users\FastComputer\.gemini\antigravity\brain\39e19d09-0fd8-42d2-838e-da00c7ef80da\scratch")
OUT_JSON = SCRATCH / "exp_final_multimodal_v2_results.json"

cons = json.load(open(SCRATCH / "exp_final_consolidation_results.json"))
RFE12_5D = cons["horizons"]["5d"]["candidates"]["5d_rfe12_twostage"]["features"]
FWD10_10D = cons["horizons"]["10d"]["candidates"]["10d_fwd10_direct"]["features"]
RFE27_20D = cons["horizons"]["20d"]["candidates"]["20d_rfe27_direct"]["features"]

# Load Track A, Track B, Old News, New News V2, KSE-100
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

# Merge Fundamentals (Track B)
fund_only = [c for c in FUND_FEATS if c in df_b.columns and c not in df_a.columns]
panel = df_a.merge(df_b[["symbol", "trading_date"] + fund_only], on=["symbol", "trading_date"], how="left")

# Merge Old News (prefixed old_news_* so both coexist cleanly)
old_news_cols = [c for c in OLD_NEWS_FEATS if c in df_c_old.columns]
df_c_old_ren = df_c_old[["symbol", "trading_date"] + old_news_cols].rename(columns={c: f"old_{c}" for c in old_news_cols})
panel = panel.merge(df_c_old_ren, on=["symbol", "trading_date"], how="left")
OLD_NEWS_REN = [f"old_{c}" for c in old_news_cols]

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

# Causal 3-state Gaussian HMM (fit strictly <= 2023-12-31, forward-only filter)
kse_daily = panel[["trading_date", "kse100_ret_1d", "mkt_kse100_vol_20d"]].drop_duplicates("trading_date").sort_values("trading_date").reset_index(drop=True)
kse_tr = kse_daily[kse_daily["trading_date"] <= "2023-12-31"].dropna()
X_kse_tr = kse_tr[["kse100_ret_1d", "mkt_kse100_vol_20d"]].to_numpy(dtype=np.float64)
gmm = GaussianMixture(n_components=3, covariance_type="full", random_state=42).fit(X_kse_tr)
ord_s = np.argsort(gmm.means_[:, 0])
means_s, covs_s = gmm.means_[ord_s], gmm.covariances_[ord_s]
tr_s = np.array([np.where(ord_s == s)[0][0] for s in gmm.predict(X_kse_tr)])
A = np.full((3, 3), 1e-3)
for t in range(len(tr_s) - 1):
    A[tr_s[t], tr_s[t + 1]] += 1.0
A /= A.sum(axis=1, keepdims=True)
def mvn_pdf(x, mu, cov):
    d = len(mu)
    diff = x - mu
    inv = np.linalg.inv(cov + 1e-6 * np.eye(d))
    det = np.linalg.det(cov + 1e-6 * np.eye(d))
    return float(np.exp(-0.5 * diff @ inv @ diff) / np.sqrt(((2 * np.pi) ** d) * max(det, 1e-12)))
alpha = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])
hp = np.zeros((len(kse_daily), 3), dtype=np.float32)
for t, row in kse_daily.iterrows():
    r1, v20 = row["kse100_ret_1d"], row["mkt_kse100_vol_20d"]
    if pd.isna(r1) or pd.isna(v20):
        hp[t] = alpha
        continue
    pa = alpha @ A
    lik = np.array([mvn_pdf(np.array([r1, v20]), means_s[k], covs_s[k]) for k in range(3)])
    post = pa * np.maximum(lik, 1e-12)
    alpha = post / post.sum()
    hp[t] = alpha
kse_daily["hmm_p_bear"], kse_daily["hmm_p_sideways"], kse_daily["hmm_p_bull"] = hp[:, 0], hp[:, 1], hp[:, 2]
panel = panel.merge(kse_daily[["trading_date", "hmm_p_bear", "hmm_p_sideways", "hmm_p_bull"]], on="trading_date", how="left")
CAUSAL_HMM = ["hmm_p_bear", "hmm_p_sideways", "hmm_p_bull"]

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
SEC_10 = ["sec_ret_5d", "sec_ret_10d", "sec_ret_20d", "sec_ret_60d", "sec_vol_20d", "sec_breadth_sma50", "rel_ret_5d_vs_sec", "rel_ret_20d_vs_sec", "sec_rel_20d_vs_kse", "sec_rel_60d_vs_kse"]

# PIT liquidity & quiet flags
panel["_tval"] = panel["close"].fillna(0.0) * panel["volume"].fillna(0.0)
panel["med_tval_20d"] = panel.groupby("symbol", sort=False)["_tval"].transform(lambda s: s.rolling(20, min_periods=5).median())
liq_thresh = float(panel[panel["yr"] <= 2023]["med_tval_20d"].median())
panel["is_pit_liquid"] = panel["med_tval_20d"].fillna(0.0) >= liq_thresh
panel["is_pit_quiet"] = (
    (panel["mkt_kse100_vol_20d"].fillna(999.0) <= 25.0)
    & (panel["vol_20d"].fillna(999.0) <= 35.0)
    & (panel["news_comp_count_5d"].fillna(0.0) == 0.0)
    & (panel["fund_statement_age_days"].fillna(999.0) >= 10.0)
)

for h in (5, 10, 20):
    panel[f"fwd_{h}d"] = panel.groupby("symbol")["close"].shift(-h) / panel["close"] - 1.0
    panel[f"end_{h}d"] = panel.groupby("symbol")["trading_date"].shift(-h)

all_dates = sorted(panel["trading_date"].unique())
d2023 = [d for d in all_dates if d.year == 2023]
d2024 = [d for d in all_dates if d.year == 2024]

def eval_full(y_true, probs, n_classes):
    if len(y_true) == 0:
        return None
    preds = np.argmax(probs, axis=1)
    prec, rec, _, _ = precision_recall_fscore_support(y_true, preds, average=None, zero_division=0)
    auc = None
    if len(np.unique(y_true)) == n_classes:
        auc = roc_auc_score(y_true, probs[:, 1]) if n_classes == 2 else roc_auc_score(y_true, probs, multi_class="ovr")
    ece, _ = compute_ece(y_true, probs)
    return {
        "n": int(len(y_true)),
        "acc": round(float(accuracy_score(y_true, preds)), 4),
        "bal_acc": round(float(balanced_accuracy_score(y_true, preds)), 4),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro")), 4),
        "auc_roc": round(float(auc), 4) if auc is not None else None,
        "per_class_precision": [round(float(x), 4) for x in prec],
        "per_class_recall": [round(float(x), 4) for x in rec],
        "log_loss": round(float(log_loss(y_true, probs, labels=list(range(n_classes)))), 4),
        "brier": round(compute_brier(y_true, probs, n_classes), 4),
        "ece": round(float(ece), 4),
    }

def run_model(tr_df, cal_df, eval_dfs, fcols, form, n_classes):
    prep = StrictTrainPreprocessor(fcols)
    prep.fit(tr_df[fcols])
    X_tr, X_cal = prep.transform(tr_df[fcols]), prep.transform(cal_df[fcols])
    y_tr, y_cal = tr_df["y"].to_numpy(), cal_df["y"].to_numpy()
    if form == "direct":
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42)
        clf.fit(X_tr, y_tr)
        t = fit_temperature(np.log(np.clip(clf.predict_proba(X_cal), 1e-12, 1.0)), y_cal)
        p_cal = apply_temp(clf.predict_proba(X_cal), t)
        probs = [apply_temp(clf.predict_proba(prep.transform(d[fcols])), t) if len(d) > 0 else np.empty((0, n_classes)) for d in eval_dfs]
        return probs, p_cal, round(float(t), 4)
    else:
        s1 = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42)
        s1.fit(X_tr, (y_tr != 1).astype(int))
        mv = y_tr != 1
        s2 = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42)
        s2.fit(X_tr[mv], (y_tr[mv] == 2).astype(int))
        def pred_c(df_t):
            if len(df_t) == 0:
                return np.empty((0, 3))
            Xt = prep.transform(df_t[fcols])
            pm, pb = s1.predict_proba(Xt)[:, 1], s2.predict_proba(Xt)[:, 1]
            pc = np.column_stack([pm * (1.0 - pb), 1.0 - pm, pm * pb])
            return pc / pc.sum(axis=1, keepdims=True)
        p_cal_raw = pred_c(cal_df)
        t = fit_temperature(np.log(np.clip(p_cal_raw, 1e-12, 1.0)), y_cal)
        p_cal = apply_temp(p_cal_raw, t)
        probs = [apply_temp(pred_c(d), t) if len(d) > 0 else np.empty((0, 3)) for d in eval_dfs]
        return probs, p_cal, round(float(t), 4)

out = {"pit_liquidity_threshold_pkr": round(liq_thresh, 2), "horizons": {}}

for h in (5, 10, 20):
    purge_2023 = set(d2023[-h:])
    purge_2024 = set(d2024[-h:])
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

    tr = sub[(sub["yr"] <= 2023) & (~sub["trading_date"].isin(purge_2023)) & (sub[f"end_{h}d"] < pd.Timestamp("2024-01-01"))]
    cal = sub[(sub["yr"] == 2024) & (~sub["trading_date"].isin(purge_2024)) & (sub[f"end_{h}d"] < pd.Timestamp("2025-01-01"))]
    ev = sub[(sub["yr"] >= 2025) & (sub["trading_date"] <= pd.Timestamp("2026-10-01"))]
    ev_q = ev[ev["is_pit_quiet"]]
    ev_liq = ev[ev["is_pit_liquid"]]
    ev_uns = sub[sub["trading_date"] > pd.Timestamp("2026-10-01")]

    # Phase 2 controlled combinations
    prod_feats = (
        TECH_FEATS + OLD_NEWS_REN if h == 5
        else (TECH_FEATS + OLD_NEWS_REN + HMM_PROXY_FEATS if h == 10 else TECH_FEATS + FUND_FEATS + OLD_NEWS_REN)
    )
    combos = [
        ("1_tech_only", TECH_FEATS, "direct"),
        ("2_tech_fund", TECH_FEATS + FUND_FEATS, "direct"),
        ("3_tech_news_v2", TECH_FEATS + NEW_NEWS_FEATS, "direct"),
        ("4_tech_fund_news_v2", TECH_FEATS + FUND_FEATS + NEW_NEWS_FEATS, "direct"),
        ("5_tech_sec", TECH_FEATS + SEC_10, "direct"),
        ("6_tech_fund_sec", TECH_FEATS + FUND_FEATS + SEC_10, "direct"),
        ("7_tech_fund_news_v2_sec", TECH_FEATS + FUND_FEATS + NEW_NEWS_FEATS + SEC_10, "direct"),
        ("8_tech_hmm_proxy", TECH_FEATS + HMM_PROXY_FEATS, "direct"),
        ("9_tech_causal_hmm", TECH_FEATS + CAUSAL_HMM, "direct"),
        ("10_prod_equiv_old_news", prod_feats, "direct"),
        ("11_redtech_news_v2", red_tech + NEW_NEWS_FEATS + (FUND_FEATS if h == 20 else []), "direct"),
    ]
    if h in (5, 10):
        combos.append(("12_redtech_news_v2_twostage", red_tech + NEW_NEWS_FEATS, "two_stage"))

    h_res = {"combinations": {}, "selective_prediction": {}, "news_subgroups": {}}
    prob_store = {}
    best_name, best_cal_acc, best_p_ev, best_p_cal = None, -1.0, None, None

    for cname, fcols, form in combos:
        fcols_u = list(dict.fromkeys(fcols))
        probs_list, p_cal, temp = run_model(tr, cal, [ev, ev_q, ev_liq, ev_uns], fcols_u, form, n_classes)
        p_ev, p_q, p_liq, p_uns = probs_list
        m_ev = eval_full(ev["y"].to_numpy(), p_ev, n_classes)
        m_q = eval_full(ev_q["y"].to_numpy(), p_q, n_classes)
        m_liq = eval_full(ev_liq["y"].to_numpy(), p_liq, n_classes)
        m_uns = eval_full(ev_uns["y"].to_numpy(), p_uns, n_classes)
        m_cal = eval_full(cal["y"].to_numpy(), p_cal, n_classes)

        h_res["combinations"][cname] = {
            "k": len(fcols_u), "formulation": form, "temperature": temp,
            "cal_2024": m_cal, "oos_25_26": m_ev, "quiet_oos": m_q, "liquid_oos": m_liq, "unseen_post_oct26": m_uns,
        }
        prob_store[cname] = p_ev
        if m_cal["acc"] > best_cal_acc:
            best_cal_acc, best_name, best_p_ev, best_p_cal = m_cal["acc"], cname, p_ev, p_cal
        print(f"[{h:2d}D] {cname:28s} (k={len(fcols_u):3d}) | Cal={m_cal['acc']:.4f} | OOS={m_ev['acc']:.4f} Bal={m_ev['bal_acc']:.4f} F1={m_ev['macro_f1']:.4f} AUC={m_ev['auc_roc']} LL={m_ev['log_loss']:.4f} | Liq={m_liq['acc']:.4f}")

    # Phase 4: Selective prediction (0.40..0.90 step 0.05) on best_name (selected by 2024 Cal)
    h_res["best_by_cal_2024"] = best_name
    y_ev = ev["y"].to_numpy()
    max_p_ev = best_p_ev.max(axis=1)
    pred_ev = np.argmax(best_p_ev, axis=1)
    sel_tbl = {}
    for thr in np.round(np.arange(0.40, 0.91, 0.05), 2):
        keep = max_p_ev >= thr
        n_acc = int(keep.sum())
        n_abs = int(len(y_ev) - n_acc)
        cov = round(float(keep.mean()), 4)
        if n_acc > 0 and len(np.unique(y_ev[keep])) == n_classes:
            cls_cov = [round(float((keep & (y_ev == c)).sum() / max((y_ev == c).sum(), 1)), 4) for c in range(n_classes)]
            sel_tbl[str(thr)] = {
                "acc": round(float(accuracy_score(y_ev[keep], pred_ev[keep])), 4),
                "bal_acc": round(float(balanced_accuracy_score(y_ev[keep], pred_ev[keep])), 4),
                "macro_f1": round(float(f1_score(y_ev[keep], pred_ev[keep], average="macro")), 4),
                "coverage": cov, "n_accepted": n_acc, "n_abstained": n_abs, "class_coverage": cls_cov,
            }
    h_res["selective_prediction"] = sel_tbl

    # Phase 5: News-specific subgroup comparison (1_tech_only vs 3_tech_news_v2 on IDENTICAL rows)
    p_t = prob_store["1_tech_only"]
    p_tn = prob_store["3_tech_news_v2"]
    sub_masks = {
        "all_oos": np.ones(len(ev), dtype=bool),
        "with_comp_news_20d": (ev["news_comp_has_news_20d"].fillna(0) == 1).to_numpy(),
        "with_comp_news_5d": (ev["news_comp_has_news_5d"].fillna(0) == 1).to_numpy(),
        "without_comp_news_20d": (ev["news_comp_has_news_20d"].fillna(0) == 0).to_numpy(),
        "pos_comp_sent_20d": (ev["news_comp_sent_20d"].fillna(0) > 0.10).to_numpy(),
        "neg_comp_sent_20d": (ev["news_comp_sent_20d"].fillna(0) < -0.10).to_numpy(),
        "high_intensity_20d": ((ev["news_comp_count_20d"].fillna(0) >= 3) | (ev["news_mkt_intensity_20d"].fillna(0) >= 0.7)).to_numpy(),
    }
    for sname, smask in sub_masks.items():
        if smask.sum() > 0:
            h_res["news_subgroups"][sname] = {
                "n": int(smask.sum()),
                "tech_only": eval_full(y_ev[smask], p_t[smask], n_classes),
                "tech_news_v2": eval_full(y_ev[smask], p_tn[smask], n_classes),
            }

    out["horizons"][f"{h}d"] = h_res

OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("Saved final multimodal v2 results to", OUT_JSON)
