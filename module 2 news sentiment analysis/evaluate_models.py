"""Full evaluation report for Module 2: accuracy, precision, recall, F1 and confusion matrices.

Run from inside the Module 2 folder:

    py evaluate_models.py
    py evaluate_models.py --test-labels artifacts\\labels\\psx_fresh_test_300_labeling_sheet.csv

1. Always: the 250 human-labelled articles, scored with 5-fold cross-validation. Every article is
   predicted by a calibrator that never saw it (the article's own fold was held out), so the
   numbers are fair. Repeated 10 times with different splits to show how stable they are.
2. With --test-labels: the fresh, two-annotator test sheet. The calibrator is trained on all
   250 articles and scored ONCE on the test articles. Only run this after labelling and
   adjudication are finished, and report whatever it shows.

Compares three systems on the same articles: raw FinBERT, the lexicon, and the stacked calibrator.
Writes artifacts/reports/model_evaluation/MODEL_EVALUATION.md, metrics JSON and confusion-matrix PNGs.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np

MODULE_ROOT = Path(__file__).resolve().parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from sentiment.stacked_calibrator import CLASSES, StackedSentimentCalibrator  # noqa: E402
from training.train_stacked_calibrator import DEV_LABELS, _features, _load_labelled  # noqa: E402

OUT = MODULE_ROOT / "artifacts" / "reports" / "model_evaluation"
SEED = 42


def report(y_true, y_pred) -> Dict:
    """Accuracy + per-class precision/recall/F1 + macro averages + confusion matrix."""
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(mp), 4),
        "macro_recall": round(float(mr), 4),
        "macro_f1": round(float(mf), 4),
        "per_class": {c: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                          "f1": round(float(f[i]), 4), "support": int(s[i])} for i, c in enumerate(CLASSES)},
        "confusion_matrix": {"rows_true_cols_pred": CLASSES,
                             "matrix": confusion_matrix(y_true, y_pred, labels=CLASSES).tolist()},
    }


def out_of_fold(X: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Each article predicted by a calibrator trained on the OTHER 4 folds."""
    from sklearn.model_selection import StratifiedKFold

    pred = np.empty(len(y), dtype=object)
    for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y):
        pred[te] = StackedSentimentCalibrator(random_state=SEED).fit(X[tr], y[tr]).predict(X[te])
    return pred


def systems_predictions(X: np.ndarray) -> Dict[str, np.ndarray]:
    labels = np.array(CLASSES)
    return {"finbert_raw": labels[X[:, :3].argmax(1)],   # columns 0-2: log FinBERT probabilities
            "lexicon": labels[X[:, 3:].argmax(1)]}        # columns 3-5: lexicon probabilities


def plot_confusion(rep: Dict, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = np.array(rep["confusion_matrix"]["matrix"])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(m, cmap="Blues")
    ax.set_xticks(range(3), CLASSES, rotation=20); ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Human label (truth)")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, m[i, j], ha="center", va="center", color="white" if m[i, j] > m.max() / 2 else "black")
    ax.set_title(f"{title}\naccuracy {rep['accuracy']:.1%} | macro-F1 {rep['macro_f1']:.3f}", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def table(reps: Dict[str, Dict]) -> List[str]:
    lines = ["| System | Accuracy | Macro precision | Macro recall | Macro F1 |", "|---|---|---|---|---|"]
    lines += [f"| {k} | {v['accuracy']:.1%} | {v['macro_precision']:.3f} | {v['macro_recall']:.3f} | {v['macro_f1']:.3f} |"
              for k, v in reps.items()]
    lines += ["", "| System | Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|---|"]
    for k, v in reps.items():
        for c in CLASSES:
            pc = v["per_class"][c]
            lines.append(f"| {k} | {c} | {pc['precision']:.3f} | {pc['recall']:.3f} | {pc['f1']:.3f} | {pc['support']} |")
    return lines


def print_reps(title: str, reps: Dict[str, Dict]) -> None:
    print(f"\n=== {title} ===")
    print(f"{'system':20s} {'accuracy':>9s} {'precision':>10s} {'recall':>8s} {'F1':>7s}   (macro averages)")
    for k, v in reps.items():
        print(f"{k:20s} {v['accuracy']:9.1%} {v['macro_precision']:10.3f} {v['macro_recall']:8.3f} {v['macro_f1']:7.3f}")
    best = reps["stacked_calibrator"]
    print("\nStacked calibrator per class:")
    for c in CLASSES:
        pc = best["per_class"][c]
        print(f"  {c:9s} precision {pc['precision']:.3f}  recall {pc['recall']:.3f}  F1 {pc['f1']:.3f}  (n={pc['support']})")


def main(test_labels: Path | None) -> Dict:
    OUT.mkdir(parents=True, exist_ok=True)
    dev = _load_labelled(DEV_LABELS, ["adjudicated_article_sentiment", "gold_label"])
    X, y = _features(dev), dev["gold"].to_numpy()

    # 1. Cross-validated report on the 250 development articles
    reps = {k: report(y, p) for k, p in systems_predictions(X).items()}
    reps["stacked_calibrator"] = report(y, out_of_fold(X, y, SEED))
    stability = [report(y, out_of_fold(X, y, s))["accuracy"] for s in range(10)]
    results: Dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "development_set": {"file": DEV_LABELS.name, "protocol": "5-fold out-of-fold predictions (calibrator); "
                            "FinBERT and lexicon need no training", "reports": reps,
                            "calibrator_accuracy_over_10_splits": {"mean": round(float(np.mean(stability)), 4),
                                                                    "std": round(float(np.std(stability)), 4)}},
    }
    print_reps(f"250 labelled articles, cross-validated (n={len(y)})", reps)
    print(f"\nCalibrator accuracy over 10 different splits: {np.mean(stability):.1%} +/- {np.std(stability):.1%}")
    for k, v in reps.items():
        plot_confusion(v, f"{k} (cross-validated, n={len(y)})", OUT / f"confusion_dev_{k}.png")

    md = ["# Module 2 model evaluation", "",
          f"Generated {results['generated_at_utc'][:16].replace('T', ' ')} UTC by `evaluate_models.py`.", "",
          f"## Development set: {len(y)} labelled articles (5-fold cross-validation)", ""] + table(reps) + [
          "", f"Calibrator accuracy over 10 different random splits: {np.mean(stability):.1%} ± {np.std(stability):.1%}.", "",
          "![FinBERT](confusion_dev_finbert_raw.png) ![Calibrator](confusion_dev_stacked_calibrator.png)", ""]

    # 2. Optional one-time final test
    if test_labels is not None:
        test = _load_labelled(Path(test_labels), ["human_verified_label", "adjudicated_article_sentiment", "gold_label"])
        overlap = set(test["article_id"]) & set(dev["article_id"])
        if overlap:
            raise SystemExit(f"{len(overlap)} test articles are also development articles; refusing.")
        Xt, yt = _features(test), test["gold"].to_numpy()
        model = StackedSentimentCalibrator(random_state=SEED).fit(X, y)
        treps = {k: report(yt, p) for k, p in systems_predictions(Xt).items()}
        treps["stacked_calibrator"] = report(yt, np.array(model.predict(Xt)))
        results["final_test_set"] = {"file": Path(test_labels).name, "reports": treps}
        print_reps(f"FINAL TEST: {Path(test_labels).name} (n={len(yt)})", treps)
        for k, v in treps.items():
            plot_confusion(v, f"{k} (final test, n={len(yt)})", OUT / f"confusion_test_{k}.png")
        md += [f"## Final test set: {len(yt)} articles ({Path(test_labels).name}), scored once", ""] + table(treps) + [
               "", "![Calibrator on test](confusion_test_stacked_calibrator.png)", ""]

    (OUT / "model_evaluation_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (OUT / "MODEL_EVALUATION.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nReport, metrics and confusion-matrix charts: {OUT}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Accuracy, precision, recall, F1 and confusion matrices")
    ap.add_argument("--test-labels", type=Path, default=None)
    main(ap.parse_args().test_labels)
