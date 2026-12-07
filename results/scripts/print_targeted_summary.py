import json
from pathlib import Path

p = Path(r"C:\Users\FastComputer\.gemini\antigravity\brain\39e19d09-0fd8-42d2-838e-da00c7ef80da\scratch\exp_targeted_news_validation_results.json")
d = json.loads(p.read_text(encoding="utf-8"))

for h in ("5d", "10d", "20d"):
    hr = d["horizons"][h]
    print(f"================ {h.upper()} ================")
    print("Baselines:", json.dumps(hr["baselines"]))
    print("--- Bootstrap vs 1_tech_only (1000 date-blocks, len=" + h[:-1] + ") ---")
    for k, v in hr["bootstrap_vs_tech_only"].items():
        if k == "1_tech_only":
            print(f"  {k:24s}: acc={v['acc_mean']:.4f} {v['acc_ci95']}")
        else:
            print(f"  {k:24s}: d_acc={v['diff_acc_mean']:+.4f} {v['diff_acc_ci95']} p={v['p_acc_gt_0']:.3f} | d_f1={v['diff_f1_mean']:+.4f} {v['diff_f1_ci95']} p={v['p_f1_gt_0']:.3f}")
    if "bootstrap_vs_tech_fund" in hr:
        print("--- Bootstrap vs tech_fund ---")
        for k, v in hr["bootstrap_vs_tech_fund"].items():
            if k == "tech_fund":
                print(f"  {k:24s}: acc={v['acc_mean']:.4f} {v['acc_ci95']}")
            else:
                print(f"  {k:24s}: d_acc={v['diff_acc_mean']:+.4f} {v['diff_acc_ci95']} p={v['p_acc_gt_0']:.3f} | d_f1={v['diff_f1_mean']:+.4f} {v['diff_f1_ci95']} p={v['p_f1_gt_0']:.3f}")

for h in ("5d", "10d", "20d"):
    hr = d["horizons"][h]
    print(f"\n================ SELECTIVE {h.upper()} (best_indiv={hr['best_individual_news_by_cal']}) ================")
    for m, splits in hr["selective_prediction"].items():
        print(f"--- {m} ---")
        for thr, r in splits["oos_25_26"].items():
            if r.get("n_accepted", 0) == 0:
                continue
            if "bal_acc" in r:
                print(f"  thr={thr}: acc={r['acc']:.4f} bal={r['bal_acc']:.4f} f1={r['macro_f1']:.4f} cov={r['coverage']:.4f} ({r['n_accepted']}/{r['n_abstained']}) ece={r['ece']:.4f} brier={r['brier']:.4f} ll={r['log_loss']:.4f} cls={r['class_coverage']}")
            else:
                print(f"  thr={thr}: acc={r['acc']} cov={r['coverage']:.4f} ({r['n_accepted']}/{r['n_abstained']}) cls={r['class_coverage']}")
