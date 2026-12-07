import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

sys.path.insert(0, r"c:\Users\FastComputer\Downloads\psx prototype\PSX-prototype-")
from investopak_fusion_research.preprocessor import StrictTrainPreprocessor
from investopak_fusion_research.train_purged_v3_models import (
    FUND_FEATS,
    TECH_FEATS,
    apply_temp,
    fit_temperature,
)

SCRATCH = Path(r"C:\Users\FastComputer\.gemini\antigravity\brain\39e19d09-0fd8-42d2-838e-da00c7ef80da\scratch")
CACHE_PARQUET = SCRATCH / "cached_wf_panel.parquet"
OUT_JSON = SCRATCH / "exp_frozen_2026_monthly_diag_results.json"

t0 = time.time()
panel = pd.read_parquet(CACHE_PARQUET)
panel["trading_date"] = pd.to_datetime(panel["trading_date"])
for h in (5, 10):
    panel[f"end_{h}d"] = pd.to_datetime(panel[f"end_{h}d"])

# Leave-one-out Quantitative Sector Context (SEC_10)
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

all_dates = sorted(panel["trading_date"].unique())
d2023 = [d for d in all_dates if d.year == 2023]
d2024 = [d for d in all_dates if d.year == 2024]

def eval_m(y_true, probs, n_classes=3):
    preds = np.argmax(probs, axis=1)
    auc = roc_auc_score(y_true, probs, multi_class="ovr") if len(np.unique(y_true)) == n_classes else None
    return {
        "n": int(len(y_true)),
        "acc": round(float(accuracy_score(y_true, preds)), 4),
        "bal_acc": round(float(balanced_accuracy_score(y_true, preds)), 4),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro")), 4),
        "auc_roc": round(float(auc), 4) if auc is not None else None,
    }

def fit_frozen(tr, cal, ev_all, fcols, mode):
    prep = StrictTrainPreprocessor(fcols).fit(tr[fcols])
    X_tr = prep.transform(tr[fcols])
    y_tr, y_cal = tr["y"].to_numpy(), cal["y"].to_numpy()
    if mode == "direct":
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42).fit(X_tr, y_tr)
        t_opt = fit_temperature(np.log(np.clip(clf.predict_proba(prep.transform(cal[fcols])), 1e-12, 1.0)), y_cal)
        p_ev = apply_temp(clf.predict_proba(prep.transform(ev_all[fcols])), t_opt)
    else:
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
        p_ev = apply_temp(pred_c(ev_all), t_opt)
    return p_ev, round(float(t_opt), 4)

out = {"horizons": {}}

for h in (5, 10):
    sub = panel.dropna(subset=[f"fwd_{h}d", f"end_{h}d"]).copy()
    r = sub[f"fwd_{h}d"].to_numpy()
    thr = 0.02 if h == 5 else 0.025
    sub["y"] = np.where(r > thr, 2, np.where(r < -thr, 0, 1))

    tr = sub[(sub["yr"] <= 2023) & (~sub["trading_date"].isin(set(d2023[-h:]))) & (sub[f"end_{h}d"] < pd.Timestamp("2024-01-01"))]
    cal = sub[(sub["yr"] == 2024) & (~sub["trading_date"].isin(set(d2024[-h:]))) & (sub[f"end_{h}d"] < pd.Timestamp("2025-01-01"))]
    ev_2026 = sub[sub["yr"] == 2026].reset_index(drop=True)
    y_tr = tr["y"].to_numpy()
    maj_cls = int(pd.Series(y_tr).value_counts().idxmax())

    if h == 5:
        models = [
            ("1_tech_only", TECH_FEATS, "direct"),
            ("2_tech_fund", TECH_FEATS + FUND_FEATS, "direct"),
            ("5_tech_sec", TECH_FEATS + SEC_10, "direct"),
            ("12_redtech_news_v2_twostage", RFE12_5D + NEW_NEWS_FEATS, "twostage"),
        ]
    else:
        models = [
            ("1_tech_only", TECH_FEATS, "direct"),
            ("2_tech_fund", TECH_FEATS + FUND_FEATS, "direct"),
            ("3_tech_news_v2", TECH_FEATS + NEW_NEWS_FEATS, "direct"),
            ("7_tech_fund_news_v2_sec", TECH_FEATS + FUND_FEATS + NEW_NEWS_FEATS + SEC_10, "direct"),
        ]

    probs_2026 = {}
    temps = {}
    for mname, fcols, mode in models:
        fcols_u = list(dict.fromkeys(fcols))
        p_ev, t_opt = fit_frozen(tr, cal, ev_2026, fcols_u, mode)
        probs_2026[mname] = p_ev
        temps[mname] = t_opt

    h_res = {"tr_cutoff": str(tr["trading_date"].max().date()), "cal_dates": f"{cal['trading_date'].min().date()}..{cal['trading_date'].max().date()}", "temps": temps, "months": {}, "post_oct01": {}, "pooled_jan_oct": {}}

    print(f"\n==================== FROZEN {h}D (Train <=2023, Cal 2024) ====================")
    for m in range(1, 11):
        m_start = pd.Timestamp(f"2026-{m:02d}-01")
        m_end = m_start + pd.offsets.MonthBegin(1)
        mask = ((ev_2026["trading_date"] >= m_start) & (ev_2026["trading_date"] < m_end)).to_numpy()
        ev_m = ev_2026[mask]
        ym = ev_m["y"].to_numpy()
        ret_col = ev_m[f"ret_{h}d"].fillna(0).to_numpy()
        dir_p = np.where(ret_col > thr, 2, np.where(ret_col < -thr, 0, 1))
        entry = {
            "stocks": int(ev_m["symbol"].nunique()),
            "n": int(len(ev_m)),
            "maj_acc": round(float((ym == maj_cls).mean()), 4),
            "dir_acc": round(float((ym == dir_p).mean()), 4),
            "models": {},
        }
        line = f"  2026-{m:02d} (stks={entry['stocks']}, n={entry['n']:4d}) | Maj={entry['maj_acc']:.4f} Dir={entry['dir_acc']:.4f}"
        for mname, _, _ in models:
            em = eval_m(ym, probs_2026[mname][mask])
            entry["models"][mname] = em
            line += f" | {mname[:10]}={em['acc']:.4f}(AUC={em['auc_roc']})"
        print(line)
        h_res["months"][f"2026-{m:02d}"] = entry

    # Exact post-2026-10-01 subset
    pmask = (ev_2026["trading_date"] > pd.Timestamp("2026-10-01")).to_numpy()
    ev_p = ev_2026[pmask]
    yp = ev_p["y"].to_numpy()
    dir_pp = np.where(ev_p[f"ret_{h}d"].fillna(0).to_numpy() > thr, 2, np.where(ev_p[f"ret_{h}d"].fillna(0).to_numpy() < -thr, 0, 1))
    h_res["post_oct01"] = {
        "stocks": int(ev_p["symbol"].nunique()), "n": int(len(ev_p)),
        "maj_acc": round(float((yp == maj_cls).mean()), 4),
        "dir_acc": round(float((yp == dir_pp).mean()), 4),
        "models": {mname: eval_m(yp, probs_2026[mname][pmask]) for mname, _, _ in models},
    }
    print(f"  POST-OCT01 (stks={h_res['post_oct01']['stocks']}, n={h_res['post_oct01']['n']}) | Maj={h_res['post_oct01']['maj_acc']:.4f} Dir={h_res['post_oct01']['dir_acc']:.4f} | " +
          " | ".join(f"{m}={h_res['post_oct01']['models'][m]['acc']:.4f}(AUC={h_res['post_oct01']['models'][m]['auc_roc']})" for m, _, _ in models))

    # Pooled Jan-Oct
    y_all = ev_2026["y"].to_numpy()
    for mname, _, _ in models:
        pm = eval_m(y_all, probs_2026[mname])
        accs = [h_res["months"][f"2026-{m:02d}"]["models"][mname]["acc"] for m in range(1, 11)]
        pm["n_months_ge_50pct"] = int(sum(a >= 0.50 for a in accs))
        pm["mean_monthly_acc"] = round(float(np.mean(accs)), 4)
        pm["std_monthly_acc"] = round(float(np.std(accs, ddof=1)), 4)
        pm["worst_month_acc"] = round(float(np.min(accs)), 4)
        h_res["pooled_jan_oct"][mname] = pm
        print(f"  POOLED {mname:28s}: Acc={pm['acc']:.4f} Bal={pm['bal_acc']:.4f} F1={pm['macro_f1']:.4f} AUC={pm['auc_roc']} | >=50%: {pm['n_months_ge_50pct']}/10 | mean={pm['mean_monthly_acc']:.4f} std={pm['std_monthly_acc']:.4f} worst={pm['worst_month_acc']:.4f}")

    out["horizons"][f"{h}d"] = h_res

OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"\nCompleted in {(time.time() - t0):.1f}s. Saved to {OUT_JSON}")
