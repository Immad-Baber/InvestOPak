"""Quality Gates & Before-and-After Comparison Report Builder (Sections 13 & 15)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from .quality_metrics import DatasetQualityScorecard


def render_before_after_markdown(
    comparisons: List[Dict[str, Any]],
    scorecards: List[DatasetQualityScorecard],
    output_md_path: Path,
) -> Path:
    lines = [
        "# InvestOPak Module 0 — Before-and-After Data Quality Report",
        "",
        "## 1. Quality Gate Scorecards",
        "",
        "> **Gate Policy**: Critical integrity or point-in-time leakage failures ALWAYS force `FAIL` regardless of aggregate numeric score.",
        "",
        "| Dataset | Gate | Score (/100) | Completeness | Validity | Uniqueness | Consistency | Timeliness | Ref. Integrity | PIT Eligibility |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sc in scorecards:
        lines.append(
            f"| `{sc.dataset_name}` | **{sc.gate_status}** | {sc.composite_score_0_100:.2f} | "
            f"{sc.completeness:.2%} | {sc.validity:.2%} | {sc.uniqueness:.2%} | "
            f"{sc.consistency:.2%} | {sc.timeliness:.2%} | {sc.referential_integrity:.2%} | {sc.pit_eligibility:.2%} |"
        )

    lines.extend(["", "### Critical Failures & Warnings", ""])
    for sc in scorecards:
        if sc.critical_failures:
            lines.append(f"- **`{sc.dataset_name}` [FAIL]**: " + "; ".join(sc.critical_failures))
        if sc.warnings:
            lines.append(f"- **`{sc.dataset_name}` [WARN]**: " + "; ".join(sc.warnings))
        if not sc.critical_failures and not sc.warnings:
            lines.append(f"- **`{sc.dataset_name}` [PASS]**: All quality gates passed.")

    lines.extend(["", "## 2. Before-and-After Comparison Tables (Actual Measured Counts)", ""])
    for comp in comparisons:
        lines.extend(
            [
                f"### {comp['title']}",
                "",
                "| Metric | Before | After | Disposition |",
                "|---|---:|---:|---|",
            ]
        )
        for row in comp["rows"]:
            lines.append(f"| {row['metric']} | {row['before']} | {row['after']} | {row['disposition']} |")
        lines.append("")

    output_md_path.parent.mkdir(parents=True, exist_ok=True)
    output_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_md_path
