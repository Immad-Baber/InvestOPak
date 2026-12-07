import json
from pathlib import Path
rs = json.loads(Path(r"C:\Users\FastComputer\.gemini\antigravity\brain\39e19d09-0fd8-42d2-838e-da00c7ef80da\scratch\exp_focused_rolling_sector_results.json").read_text())
for h in ("5d", "10d", "20d"):
    print(f"=== ROLLING {h.upper()} ===")
    for k, v in rs["horizons"][h]["rolling_windows"].items():
        p = v["pooled"]
        print(f"  {k:16s} | CalMean={p['mean_cal_acc']:.4f} | PoolAcc={p['acc']:.4f} Bal={p['bal_acc']:.4f} F1={p['macro_f1']:.4f} AUC={p['auc_roc']:.4f} Std={p['std_annual_acc']:.4f} Worst={p['worst_year_acc']:.4f}")
