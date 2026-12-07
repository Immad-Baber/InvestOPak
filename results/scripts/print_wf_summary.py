import json
from pathlib import Path

p = Path(r"C:\Users\FastComputer\.gemini\antigravity\brain\39e19d09-0fd8-42d2-838e-da00c7ef80da\scratch\exp_walkforward_fusion_results.json")
d = json.loads(p.read_text(encoding="utf-8"))

for h in ("5d", "10d", "20d"):
    hr = d["horizons"][h]
    print(f"\n==================== {h.upper()} ====================")
    print("Baselines:")
    for fk, bv in hr["fold_baselines"].items():
        print(f"  {fk}: n_tr={bv['n_tr']} n_cal={bv['n_cal']} n_ev={bv['n_ev']} stocks={bv['n_stocks']} days={bv['n_days']} dist={bv['class_dist_ev']} | maj={bv['majority_class']} | dir={bv['directional_momentum']}")
    print("RN Stability:", json.dumps(hr["rn_jaccard_stability"]))

    print("\nPooled Walk-Forward (2024+2025+2026) & Annual Stability:")
    print(f"  {'Model':14s} | {'k':>3s} | {'PoolAcc':>7s} {'Bal':>6s} {'F1':>6s} {'AUC':>6s} {'LL':>6s} {'Bri':>6s} {'ECE':>6s} | {'MeanAnn':>7s} {'StdAnn':>6s} {'Worst':>6s} | F1_24 / F2_25 / F3_26")
    for cname, pm in hr["pooled"].items():
        m = hr["models"][cname]
        f1a = m["folds"]["fold1_2024"]["eval"]["acc"]
        f2a = m["folds"]["fold2_2025"]["eval"]["acc"]
        f3a = m["folds"]["fold3_2026"]["eval"]["acc"]
        print(
            f"  {cname:14s} | {m['k']:3d} | {pm['acc']:7.4f} {pm['bal_acc']:6.4f} {pm['macro_f1']:6.4f} "
            f"{pm['auc_roc']:6.4f} {pm['log_loss']:6.4f} {pm['brier']:6.4f} {pm['ece']:6.4f} | "
            f"{pm['mean_annual_acc']:7.4f} {pm['std_annual_acc']:6.4f} {pm['worst_year_acc']:6.4f} | "
            f"{f1a:.4f} / {f2a:.4f} / {f3a:.4f}"
        )

    print("\nBootstrap vs E01_T (Pooled, block_len=" + h[:-1] + ", B=1000):")
    for cname, bv in hr["bootstrap_vs_E01_T"].items():
        if cname == "E01_T":
            print(f"  {cname:14s}: acc={bv['acc_mean']:.4f} {bv['acc_ci95']}")
        else:
            print(f"  {cname:14s}: d_acc={bv['diff_acc_mean']:+.4f} {bv['diff_acc_ci95']} p={bv['p_acc_gt_0']:.3f} | d_f1={bv['diff_f1_mean']:+.4f} {bv['diff_f1_ci95']} p={bv['p_f1_gt_0']:.3f}")

    print("\nSelective Prediction (Pooled Cal-Matched Coverage):")
    for cname, sc in hr["selective_prediction"].items():
        pm = sc["pooled_cal_matched"]
        line = f"  {cname:14s}:"
        for tc in ("target_100pct", "target_50pct", "target_30pct", "target_20pct", "target_10pct"):
            r = pm[tc]
            line += f" | {tc[7:]}: acc={r['acc']} bal={r.get('bal_acc')} f1={r.get('macro_f1')} cov={r['coverage']:.3f} ({r['n_accepted']}/{r['n_abstained']}) ece={r.get('ece')} cls={r.get('class_coverage')}"
        print(line)
