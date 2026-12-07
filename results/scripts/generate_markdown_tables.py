import json
from pathlib import Path
import numpy as np

RES = Path(r"c:\Users\FastComputer\Downloads\psx prototype\PSX-prototype-\results")
wf = json.loads((RES / "exp_walkforward_fusion_results.json").read_text(encoding="utf-8"))
hr = json.loads((RES / "exp_historical_and_repro_results.json").read_text(encoding="utf-8"))
mon = json.loads((RES / "exp_monthly_2026_results.json").read_text(encoding="utf-8"))
fdiag = json.loads((RES / "exp_frozen_2026_monthly_diag_results.json").read_text(encoding="utf-8"))
sel = json.loads((RES / "exp_final_selective_comparison_results.json").read_text(encoding="utf-8"))

# -------------------------------------------------------------------------
# 1. YEARLY_WALKFORWARD_RESULTS.md
# -------------------------------------------------------------------------
y_lines = ["# Yearly Walk-Forward Validation Results (2006–2026)\n"]

for h in ("5d", "10d", "20d"):
    y_lines.append(f"## {h.upper()} — 21-Fold Technical-Only (`T`, 52 Features)\n")
    y_lines.append("| Fold | Eval Year | Train Dates | Cal Dates | Stocks | Trading Days | Samples | `T` Acc | `T` AUC | Train-Maj Baseline |")
    y_lines.append("|---:|---:|---|---|---:|---:|---:|---:|---:|---:|")
    accs, aucs, ns = [], [], []
    for idx_f, ev_yr in enumerate(range(2006, 2024), start=1):
        d = hr["historical_t_2006_2023"][h][f"fold{idx_f}_{ev_yr}"]
        ev = d["eval"]
        accs.append(ev["acc"]); aucs.append(ev["auc_roc"]); ns.append(ev["n"])
        y_lines.append(f"| {idx_f} | {ev_yr} | `{d['tr_dates']}` | `{d['cal_dates']}` | {ev['n_stocks']} | {ev['n_days']} | {ev['n']:,} | {ev['acc']*100:.2f}% | {ev['auc_roc']:.4f} | {d['maj_acc']*100:.2f}% |")
    for f_id, tr_end, cal_yr, ev_yr in [(1, 2022, 2023, 2024), (2, 2023, 2024, 2025), (3, 2024, 2025, 2026)]:
        fk = f"fold{f_id}_{ev_yr}"
        ev = wf["horizons"][h]["models"]["E01_T"]["folds"][fk]["eval"]
        fb = wf["horizons"][h]["fold_baselines"][fk]
        accs.append(ev["acc"]); aucs.append(ev["auc_roc"]); ns.append(ev["n"])
        y_lines.append(f"| {18+f_id} | {ev_yr} | `2000..{tr_end}` | `{cal_yr}` | {fb['n_stocks']} | {fb['n_days']} | {fb['n_ev']:,} | {ev['acc']*100:.2f}% | {ev['auc_roc']:.4f} | {fb['majority_class']['acc']*100:.2f}% |")
    w_acc = sum(a * n for a, n in zip(accs, ns)) / sum(ns)
    y_lines.append(f"\n**21-Fold Summary ({h.upper()}):** Mean Annual Acc = **{np.mean(accs)*100:.2f}%**, Std = **{np.std(accs, ddof=1)*100:.2f}%**, Weighted Pooled Acc = **{w_acc*100:.2f}%** (N={sum(ns):,}), Mean AUC = **{np.mean(aucs):.4f}**\n")

y_lines.append("## 2024–2026 3-Fold Multimodal Walk-Forward Pooled Comparison\n")
for h in ("5d", "10d", "20d"):
    y_lines.append(f"### {h.upper()} (2024–2026 Pooled)\n")
    y_lines.append("| Config | k | Pooled Acc | Bal Acc | Macro-F1 | AUC | ECE | 2024 Acc | 2025 Acc | 2026 Acc |")
    y_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cname, pm in wf["horizons"][h]["pooled"].items():
        m = wf["horizons"][h]["models"][cname]
        f1a = m["folds"]["fold1_2024"]["eval"]["acc"]
        f2a = m["folds"]["fold2_2025"]["eval"]["acc"]
        f3a = m["folds"]["fold3_2026"]["eval"]["acc"]
        y_lines.append(f"| `{cname}` | {m['k']} | {pm['acc']*100:.2f}% | {pm['bal_acc']*100:.2f}% | {pm['macro_f1']*100:.2f}% | {pm['auc_roc']:.4f} | {pm['ece']:.4f} | {f1a*100:.2f}% | {f2a*100:.2f}% | {f3a*100:.2f}% |")
    y_lines.append("")

(RES / "YEARLY_WALKFORWARD_RESULTS.md").write_text("\n".join(y_lines), encoding="utf-8")

# -------------------------------------------------------------------------
# 2. MONTHLY_2026_RESULTS.md
# -------------------------------------------------------------------------
m_lines = ["# Monthly 2026 Walk-Forward & Selective Prediction Results\n"]
m_lines.append("**Latest Price Date:** `2026-11-16` (`2026-11` has `0` matured outcomes; `2026-12` has `0` rows).\n")

m_lines.append("## 1. Monthly Expanding-Window Retraining (`2026-01` .. `2026-10`) vs Annual Fold 3\n")
for h in ("5d", "10d", "20d"):
    m_lines.append(f"### {h.upper()} Monthly Table\n")
    m_lines.append("| Month | Stocks | Samples | Maj | Monthly `T` Acc (AUC) | Annual `T` Acc | Monthly `T+F` Acc (AUC) | Annual `T+F` Acc |")
    m_lines.append("|---|---:|---:|---:|---|---:|---|---:|")
    for mk, mv in mon["horizons"][h]["months"].items():
        mt, mtf = mv["monthly_T"], mv["monthly_T_F"]
        at, atf = mv["annual_T"], mv["annual_T_F"]
        m_lines.append(f"| `{mk}` | {mv['n_stocks']} | {mv['n_ev']:,} | {mv['maj_acc']*100:.2f}% | {mt['acc']*100:.2f}% ({mt['auc_roc']:.4f}) | {at['acc']*100:.2f}% | {mtf['acc']*100:.2f}% ({mtf['auc_roc']:.4f}) | {atf['acc']*100:.2f}% |")
    mp_t = mon["horizons"][h]["pooled"]["monthly_T"]
    mp_tf = mon["horizons"][h]["pooled"]["monthly_T_F"]
    ap_t = wf["horizons"][h]["models"]["E01_T"]["folds"]["fold3_2026"]["eval"]
    ap_tf = wf["horizons"][h]["models"]["E02_T_F"]["folds"]["fold3_2026"]["eval"]
    m_lines.append(f"\n- **Pooled `T`:** Annual = **{ap_t['acc']*100:.2f}%** (AUC {ap_t['auc_roc']:.4f}) vs Monthly = **{mp_t['acc']*100:.2f}%** (AUC {mp_t['auc_roc']:.4f}, Worst Month {mp_t['worst_month_acc']*100:.2f}%)")
    m_lines.append(f"- **Pooled `T+F`:** Annual = **{ap_tf['acc']*100:.2f}%** (AUC {ap_tf['auc_roc']:.4f}) vs Monthly = **{mp_tf['acc']*100:.2f}%** (AUC {mp_tf['auc_roc']:.4f}, Worst Month {mp_tf['worst_month_acc']*100:.2f}%)\n")

m_lines.append("## 2. Frozen `<=2023` / `Cal 2024` Monthly Diagnostic (`5D` & `10D`)\n")
for h in ("5d", "10d"):
    m_lines.append(f"### {h.upper()} Frozen Diagnostic\n")
    names = list(fdiag["horizons"][h]["pooled_jan_oct"].keys())
    m_lines.append("| Month | Samples | Maj | " + " | ".join(f"`{n}`" for n in names) + " |")
    m_lines.append("|---|---:|---:|" + "|".join("---:" for _ in names) + "|")
    for mk, mv in fdiag["horizons"][h]["months"].items():
        vals = " | ".join(f"{mv['models'][n]['acc']*100:.2f}%" for n in names)
        m_lines.append(f"| `{mk}` | {mv['n']:,} | {mv['maj_acc']*100:.2f}% | {vals} |")
    po = fdiag["horizons"][h]["post_oct01"]
    vals_po = " | ".join(f"{po['models'][n]['acc']*100:.2f}%" for n in names)
    m_lines.append(f"| **Post-Oct 1** | {po['n']:,} | {po['maj_acc']*100:.2f}% | {vals_po} |")
    pl = fdiag["horizons"][h]["pooled_jan_oct"]
    vals_pl = " | ".join(f"**{pl[n]['acc']*100:.2f}%**" for n in names)
    m_lines.append(f"| **Pooled Jan–Oct** | — | — | {vals_pl} |\n")

m_lines.append("## 3. Selective Prediction (`Frozen` vs `Annual` vs `Monthly`, Jan–Oct 2026)\n")
for h in ("5d", "10d", "20d"):
    m_lines.append(f"### {h.upper()} Accuracy / Actual Coverage\n")
    m_lines.append("| Strategy & Config | 100% | 75% | 50% | 30% | 20% | 10% |")
    m_lines.append("|---|---|---|---|---|---|---|")
    for sk, sv in sel["horizons"][h]["strategies"].items():
        p = sv["pooled"]
        cells = " | ".join(f"{p[tk]['acc']*100:.2f}% ({p[tk]['coverage']*100:.1f}%)" for tk in ("100pct", "75pct", "50pct", "30pct", "20pct", "10pct"))
        m_lines.append(f"| `{sk}` | {cells} |")
    m_lines.append("")

(RES / "MONTHLY_2026_RESULTS.md").write_text("\n".join(m_lines), encoding="utf-8")
print("Generated YEARLY_WALKFORWARD_RESULTS.md and MONTHLY_2026_RESULTS.md in", RES)
