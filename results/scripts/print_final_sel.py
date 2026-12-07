import json
from pathlib import Path

d = json.loads(Path(r"C:\Users\FastComputer\.gemini\antigravity\brain\39e19d09-0fd8-42d2-838e-da00c7ef80da\scratch\exp_final_selective_comparison_results.json").read_text(encoding="utf-8"))
for h in ("5d", "10d", "20d"):
    print(f"\n=== {h.upper()} (n_ev={d['horizons'][h]['n_ev']}) ===")
    for sk, sv in d["horizons"][h]["strategies"].items():
        print(f"  {sk}:")
        for tk in ("100pct", "75pct", "50pct", "30pct", "20pct", "10pct"):
            r = sv["pooled"][tk]
            print(f"    {tk:6s}: acc={r['acc']:.4f} cov={r['coverage']:.4f} n_acc={r['n_accepted']:5d} bal={r['bal_acc']:.4f} f1={r['macro_f1']:.4f} auc={r['auc_roc']}")
        if "monthly" in sv and "30pct" in sv["monthly"]:
            m30 = sv["monthly"]["30pct"]
            print("    monthly@30%:", " | ".join(f"{m[5:]}:{v['acc']}({v['coverage']:.2f})" for m, v in m30.items()))
