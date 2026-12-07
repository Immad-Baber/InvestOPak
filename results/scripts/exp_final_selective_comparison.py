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
MON_JSON = SCRATCH / "exp_monthly_2026_results.json"
OUT_JSON = SCRATCH / "exp_final_selective_comparison_results.json"

t0 = time.time()
panel = pd.read_parquet(CACHE_PARQUET)
panel["trading_date"] = pd.to_datetime(panel["trading_date"])
for h in (5, 10, 20):
    panel[f"end_{h}d"] = pd.to_datetime(panel[f"end_{h}d"])

mon_res = json.loads(MON_JSON.read_text(encoding="utf-8"))
SUP_FEATS = TECH_FEATS + FUND_FEATS
FEAT_IDX = {c: i for i, c in enumerate(SUP_FEATS)}

def eval_sel(y_true, probs, n_classes, thr):
    max_p = probs.max(axis=1)
    preds = np.argmax(probs, axis=1)
    keep = max_p >= thr
    n_acc = int(keep.sum())
    n_abs = int(len(y_true) - n_acc)
    cov = round(float(keep.mean()), 4)
    if n_acc > 0 and len(np.unique(y_true[keep])) == n_classes:
        auc = roc_auc_score(y_true[keep], probs[keep, 1]) if n_classes == 2 else roc_auc_score(y_true[keep], probs[keep], multi_class="ovr")
        return {
            "thr": round(float(thr), 4),
            "acc": round(float(accuracy_score(y_true[keep], preds[keep])), 4),
            "bal_acc": round(float(balanced_accuracy_score(y_true[keep], preds[keep])), 4),
            "macro_f1": round(float(f1_score(y_true[keep], preds[keep], average="macro")), 4),
            "auc_roc": round(float(auc), 4),
            "coverage": cov,
            "n_accepted": n_acc,
            "n_abstained": n_abs,
        }
    return {
        "thr": round(float(thr), 4),
        "acc": round(float(accuracy_score(y_true[keep], preds[keep])), 4) if n_acc > 0 else None,
        "coverage": cov,
        "n_accepted": n_acc,
        "n_abstained": n_abs,
    }

out = {"horizons": {}}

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

    ev = sub[sub["yr"] == 2026].reset_index(drop=True)
    y_ev = ev["y"].to_numpy()

    h_res = {"n_ev": int(len(ev)), "strategies": {}}

    for strat, tr_end_yr, cal_yr in [("frozen_2023", 2023, 2024), ("annual_2024", 2024, 2025)]:
        d_tr = sorted(sub[sub["yr"] == tr_end_yr]["trading_date"].unique())
        d_cal = sorted(sub[sub["yr"] == cal_yr]["trading_date"].unique())
        tr = sub[(sub["yr"] <= tr_end_yr) & (~sub["trading_date"].isin(set(d_tr[-h:]))) & (sub[f"end_{h}d"] < pd.Timestamp(f"{cal_yr}-01-01"))]
        cal = sub[(sub["yr"] == cal_yr) & (~sub["trading_date"].isin(set(d_cal[-h:]))) & (sub[f"end_{h}d"] < pd.Timestamp("2026-01-01"))]
        y_tr, y_cal = tr["y"].to_numpy(), cal["y"].to_numpy()

        prep = StrictTrainPreprocessor(SUP_FEATS).fit(tr[SUP_FEATS])
        X_tr, X_cal, X_ev = prep.transform(tr[SUP_FEATS]), prep.transform(cal[SUP_FEATS]), prep.transform(ev[SUP_FEATS])

        for cname, fcols in [("T", TECH_FEATS), ("T_F", TECH_FEATS + FUND_FEATS)]:
            skey = f"{strat}__{cname}"
            idx = [FEAT_IDX[c] for c in fcols]
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42).fit(X_tr[:, idx], y_tr)
            t_opt = fit_temperature(np.log(np.clip(clf.predict_proba(X_cal[:, idx]), 1e-12, 1.0)), y_cal)
            p_cal = apply_temp(clf.predict_proba(X_cal[:, idx]), t_opt)
            p_ev = apply_temp(clf.predict_proba(X_ev[:, idx]), t_opt)

            sel_pool = {}
            sel_monthly = {}
            for tc in (1.00, 0.75, 0.50, 0.30, 0.20, 0.10):
                thr = 0.0 if tc >= 0.999 else float(np.quantile(p_cal.max(axis=1), 1.0 - tc))
                tkey = f"{int(tc*100)}pct"
                sel_pool[tkey] = eval_sel(y_ev, p_ev, n_classes, thr)
                if tc in (1.00, 0.50, 0.30, 0.20, 0.10):
                    m_dict = {}
                    for m in range(1, 11):
                        m_start = pd.Timestamp(f"2026-{m:02d}-01")
                        m_end = m_start + pd.offsets.MonthBegin(1)
                        mm = ((ev["trading_date"] >= m_start) & (ev["trading_date"] < m_end)).to_numpy()
                        if mm.sum() > 0:
                            m_dict[f"2026-{m:02d}"] = eval_sel(y_ev[mm], p_ev[mm], n_classes, thr)
                    sel_monthly[tkey] = m_dict

            h_res["strategies"][skey] = {"temp": round(float(t_opt), 4), "pooled": sel_pool, "monthly": sel_monthly}
            print(f"[{h:2d}D] {skey:18s} | 100%={sel_pool['100pct']['acc']:.4f}(AUC={sel_pool['100pct']['auc_roc']}) | 75%={sel_pool['75pct']['acc']:.4f}(c={sel_pool['75pct']['coverage']:.3f}) | 50%={sel_pool['50pct']['acc']:.4f}(c={sel_pool['50pct']['coverage']:.3f}) | 30%={sel_pool['30pct']['acc']:.4f}(c={sel_pool['30pct']['coverage']:.3f}) | 20%={sel_pool['20pct']['acc']:.4f}(c={sel_pool['20pct']['coverage']:.3f}) | 10%={sel_pool['10pct']['acc']:.4f}(c={sel_pool['10pct']['coverage']:.3f})", flush=True)

    # Also attach Monthly pooled selective from exp_monthly_2026_results.json
    for cname in ("T", "T_F"):
        skey = f"monthly__{cname}"
        h_res["strategies"][skey] = {"pooled": mon_res["horizons"][f"{h}d"]["selective"][f"monthly_{cname}"]}
        mp = h_res["strategies"][skey]["pooled"]
        print(f"[{h:2d}D] {skey:18s} | 100%={mp['100pct']['acc']:.4f}(AUC={mp['100pct']['auc_roc']}) | 75%={mp['75pct']['acc']:.4f}(c={mp['75pct']['coverage']:.3f}) | 50%={mp['50pct']['acc']:.4f}(c={mp['50pct']['coverage']:.3f}) | 30%={mp['30pct']['acc']:.4f}(c={mp['30pct']['coverage']:.3f}) | 20%={mp['20pct']['acc']:.4f}(c={mp['20pct']['coverage']:.3f}) | 10%={mp['10pct']['acc']:.4f}(c={mp['10pct']['coverage']:.3f})", flush=True)

    out["horizons"][f"{h}d"] = h_res

OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"\nCompleted in {(time.time() - t0):.1f}s. Saved to {OUT_JSON}")
