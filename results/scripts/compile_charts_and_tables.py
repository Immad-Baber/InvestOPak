import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

sys.path.insert(0, r"c:\Users\FastComputer\Downloads\psx prototype\PSX-prototype-")
from investopak_fusion_research.train_purged_v3_models import compute_ece

SCRATCH = Path(r"C:\Users\FastComputer\.gemini\antigravity\brain\39e19d09-0fd8-42d2-838e-da00c7ef80da\scratch")
wf = json.loads((SCRATCH / "exp_walkforward_fusion_results.json").read_text(encoding="utf-8"))
rs = json.loads((SCRATCH / "exp_focused_rolling_sector_results.json").read_text(encoding="utf-8"))
hr = json.loads((SCRATCH / "exp_historical_and_repro_results.json").read_text(encoding="utf-8"))
npz = np.load(SCRATCH / "wf_fold_predictions.npz")

# -------------------------------------------------------------------------
# 1. Print Rolling vs Expanding & Sector Context Summary
# -------------------------------------------------------------------------
print("=== ROLLING (2Y/3Y) vs EXPANDING SUMMARY (2024-2026 Pooled) ===")
for h in ("5d", "10d", "20d"):
    print(f"\n--- {h.upper()} ---")
    for cname, ekey in [("T", "E01_T"), ("T_F", "E02_T_F"), ("T_N", "E03_T_N"), ("T_SN", "E05_T_SN"), ("T_RN8", "E04_T_RN8")]:
        ep = wf["horizons"][h]["pooled"][ekey]
        r2 = rs["horizons"][h]["rolling_windows"][f"roll_2y__{cname}"]["pooled"]
        r3 = rs["horizons"][h]["rolling_windows"][f"roll_3y__{cname}"]["pooled"]
        print(f"  {cname:6s}: Exp={ep['acc']:.4f} (Mean={ep['mean_annual_acc']:.4f}, Worst={ep['worst_year_acc']:.4f}) | Roll3Y={r3['acc']:.4f} (Cal={r3['mean_cal_acc']:.4f}, Worst={r3['worst_year_acc']:.4f}) | Roll2Y={r2['acc']:.4f} (Cal={r2['mean_cal_acc']:.4f}, Worst={r2['worst_year_acc']:.4f})")
    print("  Sector Context (Expanding 2024-2026):")
    for sk in ("T_Sec", "T_F_Sec", "T_SN_Sec"):
        sp = rs["horizons"][h]["sector_context"][sk]["pooled"]
        sb = rs["horizons"][h]["sector_bootstrap_vs_E01_T"][sk]
        print(f"    {sk:10s}: PoolAcc={sp['acc']:.4f} Bal={sp['bal_acc']:.4f} F1={sp['macro_f1']:.4f} AUC={sp['auc_roc']:.4f} ECE={sp['ece']:.4f} | d_acc={sb['diff_acc_mean']:+.4f} {sb['diff_acc_ci95']} p={sb['p_acc_gt_0']:.3f}")

# -------------------------------------------------------------------------
# 2. Print Missing Configs (16, 17, 19) Pooled 2024-2026
# -------------------------------------------------------------------------
print("\n=== MISSING CONFIGS (16, 17, 19) 2024-2026 ===")
for h in ("5d", "10d", "20d"):
    print(f"\n--- {h.upper()} ---")
    for cname, cv in hr["missing_fusion_2024_2026"][h].items():
        accs = [cv["folds"][f"fold{i}_{y}"]["eval"]["acc"] for i, y in [(1, 2024), (2, 2025), (3, 2026)]]
        ns = [cv["folds"][f"fold{i}_{y}"]["eval"]["n"] for i, y in [(1, 2024), (2, 2025), (3, 2026)]]
        pool_acc = sum(a * n for a, n in zip(accs, ns)) / sum(ns)
        print(f"  {cname:20s} (k={cv['k']:3d}, {cv['mode']:8s}): PoolAcc={pool_acc:.4f} | Mean={np.mean(accs):.4f} Std={np.std(accs, ddof=1):.4f} Worst={min(accs):.4f} | {accs[0]:.4f} / {accs[1]:.4f} / {accs[2]:.4f}")

# -------------------------------------------------------------------------
# 3. Print Oct-Nov 2026 Full Diagnostics
# -------------------------------------------------------------------------
print("\n=== OCT-NOV 2026 EXACT REPRODUCTION DIAGNOSTICS ===")
for h in ("5d", "10d", "20d"):
    oct_r = hr["oct_nov_2026_repro"][h]
    print(f"\n--- {h.upper()} (n={oct_r['n_uns']}, tr_cutoff={oct_r['tr_cutoff']}, cal={oct_r['cal_dates']}, eval={oct_r['eval_dates']}, maj_acc={oct_r['maj_acc']}, dir_acc={oct_r['dir_acc']}) ---")
    for mname, mv in oct_r["models"].items():
        ev = mv["eval"]
        print(f"  {mname:28s} (k={mv['k']:3d}, {mv['mode']}, T={mv['temp']}): stks={ev['n_stocks']} days={ev['n_days']} | acc={ev['acc']} bal={ev['bal_acc']} f1={ev['macro_f1']} auc={ev['auc_roc']} ece={ev['ece']}")
        print(f"    actual_dist={ev['actual_dist']} | pred_dist={ev['pred_dist']} | CM={ev['confusion_matrix']}")

# -------------------------------------------------------------------------
# 4. Task 7: Coverage Table (100%, 75%, 50%, 30%, 20%, 10%)
# -------------------------------------------------------------------------
print("\n=== TASK 7: ACCURACY VS COVERAGE (100%, 75%, 50%, 30%, 20%, 10%) ===")
cov_table_data = {}
for h in ("5d", "10d", "20d"):
    n_classes = 2 if h == "20d" else 3
    y_pool = npz[f"{h}_y_pool"]
    cands = ["E01_T", "E09_T_H", "E02_T_F", "E04_T_RN8", "E05_T_SN"]
    cov_table_data[h] = {}
    print(f"\n--- {h.upper()} ---")
    for cname in cands:
        p_pool = np.vstack([npz[f"{h}_{cname}_f{f}_ev"] for f in (1, 2, 3)])
        max_p = p_pool.max(axis=1)
        preds = np.argmax(p_pool, axis=1)
        rows = {}
        # Use Cal-matched thresholds from wf_fold_predictions? Wait: wf JSON already has 100, 50, 30, 20, 10!
        # Let's compute 75% via quantile on pooled_p OR reuse wf JSON + add 75% directly from Cal-matched if available.
        # Even cleaner: compute exact quantile thresholds for 100, 75, 50, 30, 20, 10 on p_pool AND show wf Cal-matched for 100/50/30/20/10!
        wf_sel = wf["horizons"][h]["selective_prediction"][cname]["pooled_cal_matched"]
        for tc in (1.00, 0.75, 0.50, 0.30, 0.20, 0.10):
            key = f"target_{int(tc*100)}pct"
            if key in wf_sel:
                r = wf_sel[key]
                # Compute AUC on accepted subset
                keep = max_p >= r["thr"]
                auc_sub = roc_auc_score(y_pool[keep], p_pool[keep, 1]) if n_classes == 2 else roc_auc_score(y_pool[keep], p_pool[keep], multi_class="ovr")
                r_out = dict(r)
                r_out["auc_roc"] = round(float(auc_sub), 4)
            else:
                thr = float(np.quantile(max_p, 1.0 - tc))
                keep = max_p >= thr
                auc_sub = roc_auc_score(y_pool[keep], p_pool[keep, 1]) if n_classes == 2 else roc_auc_score(y_pool[keep], p_pool[keep], multi_class="ovr")
                r_out = {
                    "acc": round(float(accuracy_score(y_pool[keep], preds[keep])), 4),
                    "bal_acc": round(float(balanced_accuracy_score(y_pool[keep], preds[keep])), 4),
                    "auc_roc": round(float(auc_sub), 4),
                    "macro_f1": round(float(f1_score(y_pool[keep], preds[keep], average="macro")), 4),
                    "coverage": round(float(keep.mean()), 4),
                    "n_accepted": int(keep.sum()),
                    "n_abstained": int(len(y_pool) - keep.sum()),
                }
            rows[key] = r_out
            print(f"  {cname:10s} | {int(tc*100):3d}%: acc={r_out['acc']:.4f} bal={r_out['bal_acc']:.4f} auc={r_out['auc_roc']:.4f} f1={r_out['macro_f1']:.4f} cov={r_out['coverage']:.4f} ({r_out['n_accepted']}/{r_out['n_abstained']})")
        cov_table_data[h][cname] = rows

# -------------------------------------------------------------------------
# 5. Generate Charts (Task 9)
# -------------------------------------------------------------------------
# Chart 1: 21-Year Annual Accuracy Trends (2006-2026) for T-only
years = list(range(2006, 2027))
fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
for ax, h, title in zip(axes, ("5d", "10d", "20d"), ("5D Three-Class (±2%)", "10D Three-Class (±2.5%)", "20D Binary (>0%)")):
    t_accs, maj_accs = [], []
    for idx_f, y in enumerate(years, start=1):
        if y <= 2023:
            item = hr["historical_t_2006_2023"][h][f"fold{idx_f}_{y}"]
            t_accs.append(item["eval"]["acc"])
            maj_accs.append(item["maj_acc"])
        else:
            f_id = y - 2023
            t_accs.append(wf["horizons"][h]["models"]["E01_T"]["folds"][f"fold{f_id}_{y}"]["eval"]["acc"])
            maj_accs.append(wf["horizons"][h]["fold_baselines"][f"fold{f_id}_{y}"]["majority_class"]["acc"])
    ax.plot(years, t_accs, marker="o", linewidth=2, label="E01_T (Technical Only)")
    ax.plot(years, maj_accs, linestyle="--", color="gray", alpha=0.8, label="Train-Majority Baseline")
    ax.axvline(2019.5, color="red", linestyle=":", alpha=0.6, label="Universe Expansion (14 -> 95+ stocks)")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    print(f"\n[21-Yr Summary {h.upper()}] Mean={np.mean(t_accs):.4f} Std={np.std(t_accs, ddof=1):.4f} Min={min(t_accs):.4f} ({years[int(np.argmin(t_accs))]}) Max={max(t_accs):.4f} ({years[int(np.argmax(t_accs))]})")
    print(f"  2006-2019 Mean={np.mean(t_accs[:14]):.4f} | 2020-2026 Mean={np.mean(t_accs[14:]):.4f}")

axes[-1].set_xticks(years)
axes[-1].set_xticklabels([str(y) for y in years], rotation=45)
plt.tight_layout()
chart1 = SCRATCH / "annual_accuracy_trends.png"
plt.savefig(chart1, dpi=150)
plt.close()

# Chart 2: Accuracy vs Coverage Trade-off (2024-2026 Pooled)
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
cov_levels = ["target_100pct", "target_75pct", "target_50pct", "target_30pct", "target_20pct", "target_10pct"]
for ax, h, title in zip(axes, ("5d", "10d", "20d"), ("5D Selective Accuracy", "10D Selective Accuracy", "20D Selective Accuracy")):
    for cname, label in [("E01_T", "T only"), ("E09_T_H", "T + HMM"), ("E02_T_F", "T + Fund"), ("E05_T_SN", "T + SentNews"), ("E04_T_RN8", "T + RedNews8")]:
        xs = [cov_table_data[h][cname][k]["coverage"] * 100 for k in cov_levels]
        ys = [cov_table_data[h][cname][k]["acc"] * 100 for k in cov_levels]
        ax.plot(xs, ys, marker="o", linewidth=1.8, label=label)
    ax.set_xlabel("Actual Prediction Coverage (%)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(title)
    ax.invert_xaxis()
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
plt.tight_layout()
chart2 = SCRATCH / "accuracy_vs_coverage.png"
plt.savefig(chart2, dpi=150)
plt.close()
print("\nSaved charts:", chart1, chart2)
