import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, roc_auc_score

SCRATCH = Path(r"C:\Users\FastComputer\.gemini\antigravity\brain\39e19d09-0fd8-42d2-838e-da00c7ef80da\scratch")
d = json.loads((SCRATCH / "exp_monthly_2026_results.json").read_text(encoding="utf-8"))
wf = json.loads((SCRATCH / "exp_walkforward_fusion_results.json").read_text(encoding="utf-8"))

print("=== CORRECTED POOLED ANNUAL (Fold 3 2026) vs MONTHLY 2026 (IDENTICAL SAMPLES) ===")
for h in ("5d", "10d", "20d"):
    print(f"\n[{h.upper()}]")
    for cname, wf_name in [("T", "E01_T"), ("T_F", "E02_T_F")]:
        ann_f3 = wf["horizons"][h]["models"][wf_name]["folds"]["fold3_2026"]["eval"]
        mon_p = d["horizons"][h]["pooled"][f"monthly_{cname}"]
        ann_accs = [mv[f"annual_{cname}"]["acc"] for mv in d["horizons"][h]["months"].values()]
        print(
            f"  Annual  {cname:3s}: n={ann_f3['n']} acc={ann_f3['acc']:.4f} bal={ann_f3['bal_acc']:.4f} f1={ann_f3['macro_f1']:.4f} auc={ann_f3['auc_roc']:.4f} ll={ann_f3['log_loss']:.4f} | mean_m={np.mean(ann_accs):.4f} std_m={np.std(ann_accs, ddof=1):.4f} worst_m={np.min(ann_accs):.4f}"
        )
        print(
            f"  Monthly {cname:3s}: n={mon_p['n']} acc={mon_p['acc']:.4f} bal={mon_p['bal_acc']:.4f} f1={mon_p['macro_f1']:.4f} auc={mon_p['auc_roc']:.4f} ll={mon_p['log_loss']:.4f} | mean_m={mon_p['mean_monthly_acc']:.4f} std_m={mon_p['std_monthly_acc']:.4f} worst_m={mon_p['worst_month_acc']:.4f}"
        )

print("\n=== 10D MONTHLY TABLE (2026-01..2026-10) ===")
for m, mv in d["horizons"]["10d"]["months"].items():
    mt, mtf = mv["monthly_T"], mv["monthly_T_F"]
    at, atf = mv["annual_T"], mv["annual_T_F"]
    print(
        f"  {m} | tr={mv['tr_dates']} cal={mv['cal_dates']} | stks={mv['n_stocks']} n={mv['n_ev']:4d} | Maj={mv['maj_acc']:.4f} | "
        f"MonT: acc={mt['acc']:.4f} bal={mt['bal_acc']:.4f} f1={mt['macro_f1']:.4f} auc={mt['auc_roc']} (Ann={at['acc']:.4f}) | "
        f"MonTF: acc={mtf['acc']:.4f} bal={mtf['bal_acc']:.4f} f1={mtf['macro_f1']:.4f} auc={mtf['auc_roc']} (Ann={atf['acc']:.4f})"
    )
