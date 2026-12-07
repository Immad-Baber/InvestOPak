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
    fit_temperature,
)

SCRATCH = Path(r"C:\Users\FastComputer\.gemini\antigravity\brain\39e19d09-0fd8-42d2-838e-da00c7ef80da\scratch")
CACHE_PARQUET = SCRATCH / "cached_wf_panel.parquet"
OUT_JSON = SCRATCH / "exp_monthly_2026_results.json"

t0 = time.time()
panel = pd.read_parquet(CACHE_PARQUET)
panel["trading_date"] = pd.to_datetime(panel["trading_date"])
for h in (5, 10, 20):
    panel[f"end_{h}d"] = pd.to_datetime(panel[f"end_{h}d"])

npz_ann = np.load(SCRATCH / "wf_fold_predictions.npz")
SUP_FEATS = TECH_FEATS + FUND_FEATS
FEAT_IDX = {c: i for i, c in enumerate(SUP_FEATS)}

print("Track A max date:", panel["trading_date"].max().date(), flush=True)
for m in range(1, 13):
    m_start = pd.Timestamp(f"2026-{m:02d}-01")
    m_end = m_start + pd.offsets.MonthBegin(1)
    sub_m = panel[(panel["trading_date"] >= m_start) & (panel["trading_date"] < m_end)]
    print(
        f"2026-{m:02d}: raw={len(sub_m):4d} | matured 5D={int(sub_m['fwd_5d'].notna().sum()):4d} "
        f"10D={int(sub_m['fwd_10d'].notna().sum()):4d} 20D={int(sub_m['fwd_20d'].notna().sum()):4d}",
        flush=True,
    )

def eval_m(y_true, probs, n_classes):
    preds = np.argmax(probs, axis=1)
    auc = None
    if len(np.unique(y_true)) == n_classes:
        auc = roc_auc_score(y_true, probs[:, 1]) if n_classes == 2 else roc_auc_score(y_true, probs, multi_class="ovr")
    return {
        "n": int(len(y_true)),
        "acc": round(float(accuracy_score(y_true, preds)), 4),
        "bal_acc": round(float(balanced_accuracy_score(y_true, preds)), 4),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro")), 4),
        "auc_roc": round(float(auc), 4) if auc is not None else None,
        "log_loss": round(float(log_loss(y_true, probs, labels=list(range(n_classes)))), 4),
    }

out = {"max_price_date": str(panel["trading_date"].max().date()), "horizons": {}}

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

    # Align with annual Fold 3 (2026) predictions from wf_fold_predictions.npz
    ev_2026_all = sub[sub["yr"] == 2026].reset_index(drop=True)
    ann_p_T = npz_ann[f"{h}d_E01_T_f3_ev"]
    ann_p_TF = npz_ann[f"{h}d_E02_T_F_f3_ev"]
    assert len(ev_2026_all) == len(ann_p_T), (len(ev_2026_all), len(ann_p_T))

    h_res = {"months": {}, "pooled": {}, "selective": {}, "october_2026": {}}
    m_probs = {"T": [], "T_F": []}
    m_cal_probs = {"T": [], "T_F": []}
    m_y = []
    m_months = []

    for m in range(1, 13):
        m_start = pd.Timestamp(f"2026-{m:02d}-01")
        m_end = m_start + pd.offsets.MonthBegin(1)
        ev_mask = (ev_2026_all["trading_date"] >= m_start) & (ev_2026_all["trading_date"] < m_end)
        ev = ev_2026_all[ev_mask]
        if len(ev) == 0:
            continue

        cal_start = m_start - pd.DateOffset(years=1)
        tr = sub[(sub["trading_date"] < cal_start) & (sub[f"end_{h}d"] < cal_start)]
        cal = sub[(sub["trading_date"] >= cal_start) & (sub["trading_date"] < m_start) & (sub[f"end_{h}d"] < m_start)]

        y_tr, y_cal, y_ev = tr["y"].to_numpy(), cal["y"].to_numpy(), ev["y"].to_numpy()
        m_y.append(y_ev)
        m_months.append(np.full(len(y_ev), m))

        maj_cls = int(pd.Series(y_tr).value_counts().idxmax())
        maj_acc = round(float((y_ev == maj_cls).mean()), 4)

        prep = StrictTrainPreprocessor(SUP_FEATS).fit(tr[SUP_FEATS])
        X_tr, X_cal, X_ev = prep.transform(tr[SUP_FEATS]), prep.transform(cal[SUP_FEATS]), prep.transform(ev[SUP_FEATS])

        m_entry = {
            "month": f"2026-{m:02d}",
            "tr_dates": f"{tr['trading_date'].min().date()}..{tr['trading_date'].max().date()}",
            "cal_dates": f"{cal['trading_date'].min().date()}..{cal['trading_date'].max().date()}",
            "n_tr": int(len(tr)), "n_cal": int(len(cal)), "n_ev": int(len(ev)),
            "n_stocks": int(ev["symbol"].nunique()),
            "maj_acc": maj_acc,
            "annual_T": eval_m(y_ev, ann_p_T[ev_mask.to_numpy()], n_classes),
            "annual_T_F": eval_m(y_ev, ann_p_TF[ev_mask.to_numpy()], n_classes),
        }

        for cname, fcols in [("T", TECH_FEATS), ("T_F", TECH_FEATS + FUND_FEATS)]:
            idx = [FEAT_IDX[c] for c in fcols]
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42).fit(X_tr[:, idx], y_tr)
            t_opt = fit_temperature(np.log(np.clip(clf.predict_proba(X_cal[:, idx]), 1e-12, 1.0)), y_cal)
            p_cal = apply_temp(clf.predict_proba(X_cal[:, idx]), t_opt)
            p_ev = apply_temp(clf.predict_proba(X_ev[:, idx]), t_opt)
            m_entry[f"monthly_{cname}"] = eval_m(y_ev, p_ev, n_classes)
            m_probs[cname].append(p_ev)
            m_cal_probs[cname].append(p_cal)

        h_res["months"][f"2026-{m:02d}"] = m_entry
        print(
            f"[{h:2d}D 2026-{m:02d}] n={len(ev):4d} stks={ev['symbol'].nunique():2d} | Maj={maj_acc:.4f} | "
            f"Mon T={m_entry['monthly_T']['acc']:.4f} (Ann={m_entry['annual_T']['acc']:.4f}) | "
            f"Mon T+F={m_entry['monthly_T_F']['acc']:.4f} (Ann={m_entry['annual_T_F']['acc']:.4f})",
            flush=True,
        )

    # Pooled comparison on identical 2026 matured rows
    y_pool = np.concatenate(m_y)
    for cname, ann_p in [("T", ann_p_T), ("T_F", ann_p_TF)]:
        p_mon = np.vstack(m_probs[cname])
        p_cal_all = np.vstack(m_cal_probs[cname])
        ann_accs = [mv[f"annual_{cname}"]["acc"] for mv in h_res["months"].values()]
        mon_accs = [mv[f"monthly_{cname}"]["acc"] for mv in h_res["months"].values()]
        h_res["pooled"][f"annual_{cname}"] = {
            **eval_m(y_pool, ann_p, n_classes),
            "mean_monthly_acc": round(float(np.mean(ann_accs)), 4),
            "std_monthly_acc": round(float(np.std(ann_accs, ddof=1)), 4),
            "worst_month_acc": round(float(np.min(ann_accs)), 4),
        }
        h_res["pooled"][f"monthly_{cname}"] = {
            **eval_m(y_pool, p_mon, n_classes),
            "mean_monthly_acc": round(float(np.mean(mon_accs)), 4),
            "std_monthly_acc": round(float(np.std(mon_accs, ddof=1)), 4),
            "worst_month_acc": round(float(np.min(mon_accs)), 4),
        }

        # Selective prediction using Cal-frozen thresholds (100, 75, 50, 30, 20, 10%)
        sel_tbl = {}
        for tc in (1.00, 0.75, 0.50, 0.30, 0.20, 0.10):
            # Per-month frozen threshold from that month's Cal split
            keep_parts = []
            for f_idx in range(len(m_probs[cname])):
                pc = m_cal_probs[cname][f_idx]
                pe = m_probs[cname][f_idx]
                thr = 0.0 if tc >= 0.999 else float(np.quantile(pc.max(axis=1), 1.0 - tc))
                keep_parts.append(pe.max(axis=1) >= thr)
            keep = np.concatenate(keep_parts)
            n_acc = int(keep.sum())
            if n_acc > 0 and len(np.unique(y_pool[keep])) == n_classes:
                sel_tbl[f"{int(tc*100)}pct"] = {
                    **eval_m(y_pool[keep], p_mon[keep], n_classes),
                    "coverage": round(float(keep.mean()), 4),
                    "n_accepted": n_acc,
                    "n_abstained": int(len(y_pool) - n_acc),
                }
        h_res["selective"][f"monthly_{cname}"] = sel_tbl

    if "2026-10" in h_res["months"]:
        h_res["october_2026"] = h_res["months"]["2026-10"]
    out["horizons"][f"{h}d"] = h_res

OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"\nCompleted monthly 2026 experiment in {(time.time() - t0)/60:.1f} min. Saved to {OUT_JSON}", flush=True)
