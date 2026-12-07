import json
from pathlib import Path

d = json.loads(Path(r"C:\Users\FastComputer\.gemini\antigravity\brain\39e19d09-0fd8-42d2-838e-da00c7ef80da\scratch\exp_monthly_2026_results.json").read_text(encoding="utf-8"))

for h in ("5d", "10d", "20d"):
    hr = d["horizons"][h]
    print(f"\n==================== {h.upper()} ====================")
    print("Monthly Table:")
    for m, mv in hr["months"].items():
        mt, mtf = mv["monthly_T"], mv["monthly_T_F"]
        at, atf = mv["annual_T"], mv["annual_T_F"]
        print(
            f"  {m} | tr={mv['tr_dates']} cal={mv['cal_dates']} | stks={mv['n_stocks']} n={mv['n_ev']:4d} | Maj={mv['maj_acc']:.4f} | "
            f"MonT: acc={mt['acc']:.4f} bal={mt['bal_acc']:.4f} f1={mt['macro_f1']:.4f} auc={mt['auc_roc']} (Ann={at['acc']:.4f}) | "
            f"MonTF: acc={mtf['acc']:.4f} bal={mtf['bal_acc']:.4f} f1={mtf['macro_f1']:.4f} auc={mtf['auc_roc']} (Ann={atf['acc']:.4f})"
        )
    print("\nPooled Monthly vs Annual (identical 2026 matured rows):")
    for k, pv in hr["pooled"].items():
        print(f"  {k:14s}: n={pv['n']} acc={pv['acc']:.4f} bal={pv['bal_acc']:.4f} f1={pv['macro_f1']:.4f} auc={pv['auc_roc']} ll={pv['log_loss']:.4f} | mean={pv['mean_monthly_acc']:.4f} std={pv['std_monthly_acc']:.4f} worst={pv['worst_month_acc']:.4f}")
    print("\nSelective Prediction (Monthly Cal-Frozen Thresholds):")
    for k, sv in hr["selective"].items():
        print(f"  {k}:")
        for tc, r in sv.items():
            print(f"    tgt={tc:6s}: cov={r['coverage']:.4f} ({r['n_accepted']}/{r['n_abstained']}) | acc={r['acc']:.4f} bal={r['bal_acc']:.4f} f1={r['macro_f1']:.4f} auc={r['auc_roc']}")
