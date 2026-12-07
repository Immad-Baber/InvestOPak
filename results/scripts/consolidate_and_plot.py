import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
import sys
sys.path.insert(0, r"c:\Users\FastComputer\Downloads\psx prototype\PSX-prototype-")
from investopak_fusion_research.train_purged_v3_models import compute_ece

SCRATCH = Path(r"C:\Users\FastComputer\.gemini\antigravity\brain\39e19d09-0fd8-42d2-838e-da00c7ef80da\scratch")
wf = json.loads((SCRATCH / "exp_walkforward_fusion_results.json").read_text(encoding="utf-8"))
rs = json.loads((SCRATCH / "exp_focused_rolling_sector_results.json").read_text(encoding="utf-8"))
hr = json.loads((SCRATCH / "exp_historical_and_repro_results.json").read_text(encoding="utf-8"))
npz = np.load(SCRATCH / "wf_fold_predictions.npz")

# ---------------------------------------------------------------------
# 1. Print 21-Fold Historical T-Only Summary (2006..2026)
# ---------------------------------------------------------------------
print("=== 21-FOLD HISTORICAL T-ONLY SUMMARY (2006..2026) ===")
trends = {}
for h in ("5d", "10d", "20d"):
    rows = []
    for idx_f, ev_yr in enumerate(range(2006, 2024), start=1):
        d = hr["historical_t_2006_2023"][h][f"fold{idx_f}_{ev_yr}"]
        rows.append((idx_f, d["tr_dates"], d["cal_dates"], ev_yr, d["eval"]["n_stocks"], d["eval"]["n_days"], d["eval"]["n"], d["eval"]["acc"], d["eval"]["auc_roc"], d["maj_acc"]))
    for f_id, tr_end, cal_yr, ev_yr in [(1, 2022, 2023, 2024), (2, 2023, 2024, 2025), (3, 2024, 2025, 2026)]:
        fk = f"fold{f_id}_{ev_yr}"
        m = wf["horizons"][h]["models"]["E01_T"]["folds"][fk]
        fb = wf["horizons"][h]["fold_baselines"][fk]
        rows.append((18 + f_id, f"2000/2002..{tr_end}", f"{cal_yr}", ev_yr, fb["n_stocks"], fb["n_days"], fb["n_ev"], m["eval"]["acc"], m["eval"]["auc_roc"], fb["majority_class"]["acc"]))
    trends[h] = rows
    accs = [r[7] for r in rows]
    aucs = [r[8] for r in rows]
    tot_n = sum(r[6] for r in rows)
    w_acc = sum(r[6] * r[7] for r in rows) / tot_n
    print(f"\n[{h.upper()}] 21-fold MeanAcc={np.mean(accs):.4f} Std={np.std(accs, ddof=1):.4f} Min={np.min(accs):.4f} ({rows[int(np.argmin(accs))][3]}) Max={np.max(accs):.4f} ({rows[int(np.argmax(accs))][3]}) | WeightedPoolAcc={w_acc:.4f} (N={tot_n}) | MeanAUC={np.mean(aucs):.4f}")
    for r in rows:
        print(f"  F{r[0]:02d} {r[3]} | stks={r[4]:3d} days={r[5]:3d} n={r[6]:5d} | T={r[7]:.4f} AUC={r[8]:.4f} Maj={r[9]:.4f}")

# ---------------------------------------------------------------------
# 2. Missing Fusion Configs (16, 17, 19) + Sector (14, 15, 18) on 2024..2026
# ---------------------------------------------------------------------
print("\n=== SHORTLISTED & MISSING FUSION CONFIGS ON COMMON 2024-2026 FOLDS ===")
for h in ("5d", "10d", "20d"):
    print(f"\n[{h.upper()}]")
    for sname in ("T_Sec", "T_F_Sec", "T_SN_Sec"):
        d = rs["horizons"][h]["sector_context"][sname]
        f1, f2, f3 = d["folds"]["fold1_2024"]["eval"], d["folds"]["fold2_2025"]["eval"], d["folds"]["fold3_2026"]["eval"]
        p = d["pooled"]
        print(f"  {sname:18s} (k={d['k']:3d}): Pool={p['acc']:.4f} Bal={p['bal_acc']:.4f} F1={p['macro_f1']:.4f} AUC={p['auc_roc']:.4f} ECE={p['ece']:.4f} | 24={f1['acc']:.4f} 25={f2['acc']:.4f} 26={f3['acc']:.4f}")
    for mname in ("16_T_N_S", "17_T_N_F_S", "19_RedTech_N_2stage"):
        d = hr["missing_fusion_2024_2026"][h][mname]
        f1, f2, f3 = d["folds"]["fold1_2024"]["eval"], d["folds"]["fold2_2025"]["eval"], d["folds"]["fold3_2026"]["eval"]
        n1, n2, n3 = f1["n"], f2["n"], f3["n"]
        w_acc = (n1*f1["acc"] + n2*f2["acc"] + n3*f3["acc"]) / (n1+n2+n3)
        print(f"  {mname:18s} (k={d['k']:3d}): WPool~={w_acc:.4f} | 24={f1['acc']:.4f} (F1={f1['macro_f1']:.4f}) 25={f2['acc']:.4f} (F1={f2['macro_f1']:.4f}) 26={f3['acc']:.4f} (F1={f3['macro_f1']:.4f})")

# ---------------------------------------------------------------------
# 3. Oct-Nov 2026 Exact Reproduction Summary
# ---------------------------------------------------------------------
print("\n=== OCT-NOV 2026 EXACT REPRODUCTION (100% Coverage, Retrospective) ===")
for h in ("5d", "10d", "20d"):
    o = hr["oct_nov_2026_repro"][h]
    print(f"\n[{h.upper()}] n={o['n_uns']} dates={o['eval_dates']} tr_cutoff={o['tr_cutoff']} cal={o['cal_dates']} | Maj={o['maj_acc']} Dir={o['dir_acc']}")
    for mname, mv in o["models"].items():
        ev = mv["eval"]
        print(f"  {mname:28s} (k={mv['k']:3d}, {mv['mode']}, T={mv['temp']}): stks={ev['n_stocks']} days={ev['n_days']} | Acc={ev['acc']:.4f} Bal={ev['bal_acc']:.4f} F1={ev['macro_f1']:.4f} AUC={ev['auc_roc']} | actual={ev['actual_dist']} pred={ev['pred_dist']} CM={ev['confusion_matrix']}")

# ---------------------------------------------------------------------
# 4. Task 7: Accuracy vs Coverage (100%, 75%, 50%, 30%, 20%, 10%)
#    Using saved wf_fold_predictions.npz + pooled Cal-matched thresholds
# ---------------------------------------------------------------------
print("\n=== TASK 7: ACCURACY VS COVERAGE (100%, 75%, 50%, 30%, 20%, 10%) ===")
cov_plot_data = {}
for h in ("5d", "10d", "20d"):
    n_classes = 2 if h == "20d" else 3
    y_pool = npz[f"{h}_y_pool"]
    cands = ["E01_T", "E09_T_H", "E02_T_F", "E04_T_RN8", "E05_T_SN"]
    cov_plot_data[h] = {}
    print(f"\n[{h.upper()}]")
    for cname in cands:
        p_pool = np.vstack([npz[f"{h}_{cname}_f{f_id}_ev"] for f_id in (1, 2, 3)])
        max_p = p_pool.max(axis=1)
        preds = np.argmax(p_pool, axis=1)
        auc_all = roc_auc_score(y_pool, p_pool[:, 1]) if n_classes == 2 else roc_auc_score(y_pool, p_pool, multi_class="ovr")
        pts = []
        for tc in (1.00, 0.75, 0.50, 0.30, 0.20, 0.10):
            if tc in (1.00, 0.50, 0.30, 0.20, 0.10):
                r = wf["horizons"][h]["selective_prediction"][cname]["pooled_cal_matched"][f"target_{int(tc*100)}pct"]
                keep = max_p >= r["thr"]
                auc_k = roc_auc_score(y_pool[keep], p_pool[keep, 1]) if n_classes == 2 else roc_auc_score(y_pool[keep], p_pool[keep], multi_class="ovr")
                pts.append((r["coverage"], r["acc"]))
                print(f"  {cname:10s} | tgt={int(tc*100):3d}% -> cov={r['coverage']:.4f} acc={r['acc']:.4f} bal={r['bal_acc']:.4f} auc={auc_k:.4f} f1={r['macro_f1']:.4f} ({r['n_accepted']}/{r['n_abstained']})")
            else:
                thr75 = float(np.quantile(max_p, 0.25))
                keep = max_p >= thr75
                auc_k = roc_auc_score(y_pool[keep], p_pool[keep, 1]) if n_classes == 2 else roc_auc_score(y_pool[keep], p_pool[keep], multi_class="ovr")
                acc_k = float(accuracy_score(y_pool[keep], preds[keep]))
                bal_k = float(balanced_accuracy_score(y_pool[keep], preds[keep]))
                f1_k = float(f1_score(y_pool[keep], preds[keep], average="macro"))
                cov_k = float(keep.mean())
                pts.append((cov_k, acc_k))
                print(f"  {cname:10s} | tgt= 75% -> cov={cov_k:.4f} acc={acc_k:.4f} bal={bal_k:.4f} auc={auc_k:.4f} f1={f1_k:.4f} ({int(keep.sum())}/{int(len(y_pool)-keep.sum())})")
        cov_plot_data[h][cname] = pts

# ---------------------------------------------------------------------
# 5. Generate Charts (Task 9)
# ---------------------------------------------------------------------
# Chart 1: 21-Year Annual Accuracy Trends
fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
for ax, (h, title) in zip(axes, [("5d", "5D (3-Class ±2%)"), ("10d", "10D (3-Class ±2.5%)"), ("20d", "20D (Binary >0%)")]):
    yrs = [r[3] for r in trends[h]]
    accs = [r[7] * 100 for r in trends[h]]
    majs = [r[9] * 100 for r in trends[h]]
    ax.plot(yrs, accs, marker="o", linewidth=2, label=f"Technical Only (T)")
    ax.plot(yrs, majs, linestyle="--", marker="x", alpha=0.75, label="Train-Majority Baseline")
    ax.axvline(2019.5, color="gray", linestyle=":", alpha=0.7, label="Universe Expansion (14 -> 95+ stocks)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"{title} — 21-Fold Expanding Walk-Forward Accuracy (2006–2026)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
axes[-1].set_xlabel("Evaluation Year")
axes[-1].set_xticks(range(2006, 2027, 2))
plt.tight_layout()
p1 = SCRATCH / "annual_accuracy_trends.png"
plt.savefig(p1, dpi=150)
plt.close()

# Chart 2: Accuracy vs Coverage Trade-off
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
for ax, (h, title) in zip(axes, [("5d", "5D (3-Class)"), ("10d", "10D (3-Class)"), ("20d", "20D (Binary)")]):
    for cname, pts in cov_plot_data[h].items():
        pts_s = sorted(pts, key=lambda x: x[0])
        ax.plot([x[0]*100 for x in pts_s], [x[1]*100 for x in pts_s], marker="o", linewidth=1.8, label=cname)
    ax.set_xlabel("Prediction Coverage (%)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"{title} — Accuracy vs Coverage (2024–2026 Pooled)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
plt.tight_layout()
p2 = SCRATCH / "accuracy_vs_coverage.png"
plt.savefig(p2, dpi=150)
plt.close()
print("\nSaved charts:", p1, p2)
