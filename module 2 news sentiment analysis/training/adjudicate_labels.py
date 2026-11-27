"""Combine two annotators' blind labels: agreement statistics + verified labels + disagreement list.

    python -m training.adjudicate_labels --sheet artifacts/labels/psx_fresh_test_300_labeling_sheet.csv --annotators manahil taha

* Rows where both annotators agree get that label in `human_verified_label` and
  `is_human_verified = True` in the ORIGINAL sheet (a backup is written first).
* Rows where they disagree are written to <sheet>__disagreements.csv. Discuss them together,
  fill `agreed_label`, and run again with --resolved to mark those rows verified too.
* Cohen's kappa measures agreement beyond chance. Report it in the thesis: as a rough guide
  0.4-0.6 is moderate, 0.6-0.8 substantial. Financial sentiment is genuinely ambiguous,
  so a kappa around 0.6 is normal and honest.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

CLASSES = ["POSITIVE", "NEGATIVE", "NEUTRAL"]


def adjudicate(sheet: Path, annotators: list, resolved: Path | None = None) -> dict:
    from sklearn.metrics import cohen_kappa_score

    a_name, b_name = annotators
    a = pd.read_csv(sheet.with_name(f"{sheet.stem}__{a_name}.csv"), dtype=str).fillna("")
    b = pd.read_csv(sheet.with_name(f"{sheet.stem}__{b_name}.csv"), dtype=str).fillna("")
    m = a[["article_id", "headline", "label", "off_domain"]].merge(
        b[["article_id", "label", "off_domain"]], on="article_id", suffixes=(f"_{a_name}", f"_{b_name}"))
    la, lb = m[f"label_{a_name}"], m[f"label_{b_name}"]
    both = la.isin(CLASSES) & lb.isin(CLASSES)
    m = m[both].copy()
    la, lb = la[both], lb[both]
    agree = la == lb
    stats = {
        "rows_labelled_by_both": int(len(m)),
        "raw_agreement": round(float(agree.mean()), 4) if len(m) else None,
        "cohens_kappa": round(float(cohen_kappa_score(la, lb, labels=CLASSES)), 4) if len(m) > 1 else None,
        "disagreements": int((~agree).sum()),
    }
    final = m.loc[agree, ["article_id"]].assign(label=la[agree].values)
    if resolved is not None and resolved.exists():
        r = pd.read_csv(resolved, dtype=str).fillna("")
        r = r[r["agreed_label"].str.upper().isin(CLASSES)]
        final = pd.concat([final, r[["article_id"]].assign(label=r["agreed_label"].str.upper())])
        stats["resolved_by_discussion"] = int(len(r))
    else:
        m.loc[~agree].assign(agreed_label="").to_csv(sheet.with_name(f"{sheet.stem}__disagreements.csv"), index=False)

    src = pd.read_csv(sheet, dtype=str).fillna("")
    backup = sheet.with_name(f"{sheet.stem}.pre_adjudication_backup.csv")
    if not backup.exists():
        shutil.copy2(sheet, backup)
    lab = dict(zip(final["article_id"], final["label"]))
    src["human_verified_label"] = src["article_id"].map(lab).fillna(src.get("human_verified_label", ""))
    src["is_human_verified"] = src["article_id"].isin(lab.keys())
    src.to_csv(sheet, index=False, encoding="utf-8")
    stats["rows_now_verified"] = int(src["is_human_verified"].sum())
    stats["verified_class_counts"] = src.loc[src["is_human_verified"], "human_verified_label"].value_counts().to_dict()
    sheet.with_name(f"{sheet.stem}__agreement.json").write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", type=Path, required=True)
    ap.add_argument("--annotators", nargs=2, required=True)
    ap.add_argument("--resolved", type=Path, default=None, help="disagreements CSV with agreed_label filled")
    a = ap.parse_args()
    print(json.dumps(adjudicate(a.sheet, a.annotators, a.resolved), indent=2))
