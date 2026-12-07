import json
from pathlib import Path
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
import sys
sys.path.insert(0, r"c:\Users\FastComputer\Downloads\psx prototype\PSX-prototype-")
from investopak_fusion_research.train_purged_v3_models import compute_brier, compute_ece

SCRATCH = Path(r"C:\Users\FastComputer\.gemini\antigravity\brain\39e19d09-0fd8-42d2-838e-da00c7ef80da\scratch")
res = json.loads((SCRATCH / "exp_walkforward_fusion_results.json").read_text(encoding="utf-8"))
npz = np.load(SCRATCH / "wf_fold_predictions.npz")

# Item 1: 2026 20D (Fold 3) deep dive
y20_pool = npz["20d_y_pool"]
d20_pool = npz["20d_dates_pool"]
# Fold 3 is 2026 (last 17139 rows of 20d_y_pool)
n_f1 = res["horizons"]["20d"]["fold_baselines"]["fold1_2024"]["n_ev"]
n_f2 = res["horizons"]["20d"]["fold_baselines"]["fold2_2025"]["n_ev"]
n_f3 = res["horizons"]["20d"]["fold_baselines"]["fold3_2026"]["n_ev"]
y_2026 = y20_pool[n_f1 + n_f2 :]
assert len(y_2026) == n_f3 == 17139

print("=== ITEM 1: 2026 20D (Fold 3, n=17139) ===")
print("True 2026 20D class dist:", {0: int((y_2026 == 0).sum()), 1: int((y_2026 == 1).sum())},
      f"(class 0 share = {(y_2026==0).mean():.4f}, class 1 share = {(y_2026==1).mean():.4f})")

for cname in ("E01_T", "E03_T_N", "E04_T_RN8"):
    p = npz[f"20d_{cname}_f3_ev"]
    pred = np.argmax(p, axis=1)
    cm = confusion_matrix(y_2026, pred, labels=[0, 1])
    rec0 = cm[0, 0] / cm[0].sum()
    rec1 = cm[1, 1] / cm[1].sum()
    ece, _ = compute_ece(y_2026, p)
    bri = compute_brier(y_2026, p, 2)
    auc = roc_auc_score(y_2026, p[:, 1])
    print(f"\nModel: {cname}")
    print(f"  Acc={accuracy_score(y_2026, pred):.4f} | BalAcc={balanced_accuracy_score(y_2026, pred):.4f} | MacroF1={f1_score(y_2026, pred, average='macro'):.4f} | AUC={auc:.4f}")
    print(f"  ECE={ece:.4f} | Brier={bri:.4f}")
    print(f"  Pred class dist: {{0: {int((pred==0).sum())} ({(pred==0).mean():.4f}), 1: {int((pred==1).sum())} ({(pred==1).mean():.4f})}}")
    print(f"  Class-wise recall: [class 0: {rec0:.4f}, class 1: {rec1:.4f}]")
    print(f"  Confusion Matrix (rows=true [0,1], cols=pred [0,1]): {cm.tolist()}")

# Item 2: Training-majority vs Evaluation-majority across all horizons & folds
print("\n=== ITEM 2: Training-Majority vs Evaluation-Majority Baselines ===")
for h in ("5d", "10d", "20d"):
    print(f"\nHorizon {h.upper()}:")
    for fk, bv in res["horizons"][h]["fold_baselines"].items():
        dist = bv["class_dist_ev"]
        tot = sum(dist.values())
        ev_maj_cls = max(dist, key=lambda k: dist[k])
        ev_maj_prop = dist[ev_maj_cls] / tot
        tr_maj = bv["majority_class"]
        print(f"  {fk}: TrainMajCls={tr_maj['class']} -> TrainMajAcc_on_Ev={tr_maj['acc']:.4f} | EvMajCls={ev_maj_cls} -> EvMajProp={ev_maj_prop:.4f} | dist={dist}")
