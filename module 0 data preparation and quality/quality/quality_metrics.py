"""Transparent Data Quality Scoring & Pass/Warn/Fail Quality Gates (Sections 13 & 15).

Documented composite score formula (0–100):
    score = 100 * (
        0.15 * completeness +
        0.20 * validity +
        0.15 * uniqueness +
        0.15 * consistency +
        0.10 * timeliness +
        0.10 * referential_integrity +
        0.15 * pit_eligibility
    )

CRITICAL LIMITATION & GATE RULE:
A high aggregate score NEVER conceals a critical failure. Any critical failure
(invalid OHLCV, unresolved price conflicts, future leakage, broken company mapping,
duplicate training keys, or unverified PIT timestamps inside strict PIT tables)
immediately forces `gate_status = "FAIL"`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

SCORE_WEIGHTS: Dict[str, float] = {
    "completeness": 0.15,
    "validity": 0.20,
    "uniqueness": 0.15,
    "consistency": 0.15,
    "timeliness": 0.10,
    "referential_integrity": 0.10,
    "pit_eligibility": 0.15,
}


@dataclass
class DatasetQualityScorecard:
    dataset_name: str
    completeness: float
    validity: float
    uniqueness: float
    consistency: float
    timeliness: float
    referential_integrity: float
    pit_eligibility: float
    composite_score_0_100: float
    gate_status: str                 # PASS | WARN | FAIL
    critical_failures: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    score_formula: str = "Weighted sum: 0.15*completeness + 0.20*validity + 0.15*uniqueness + 0.15*consistency + 0.10*timeliness + 0.10*referential_integrity + 0.15*pit_eligibility"
    limitations: str = "Composite score summarizes structural hygiene only; critical integrity or PIT leakage failures always override the numeric score and force FAIL."

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_dataset_quality(
    dataset_name: str,
    completeness: float,
    validity: float,
    uniqueness: float,
    consistency: float,
    timeliness: float,
    referential_integrity: float,
    pit_eligibility: float,
    critical_failures: List[str] | None = None,
    warnings: List[str] | None = None,
) -> DatasetQualityScorecard:
    dims = {
        "completeness": max(0.0, min(1.0, float(completeness))),
        "validity": max(0.0, min(1.0, float(validity))),
        "uniqueness": max(0.0, min(1.0, float(uniqueness))),
        "consistency": max(0.0, min(1.0, float(consistency))),
        "timeliness": max(0.0, min(1.0, float(timeliness))),
        "referential_integrity": max(0.0, min(1.0, float(referential_integrity))),
        "pit_eligibility": max(0.0, min(1.0, float(pit_eligibility))),
    }
    composite = round(100.0 * sum(dims[k] * w for k, w in SCORE_WEIGHTS.items()), 2)
    crits = list(critical_failures or [])
    warns = list(warnings or [])

    if crits:
        gate = "FAIL"
    elif warns or composite < 85.0:
        gate = "WARN"
    else:
        gate = "PASS"

    return DatasetQualityScorecard(
        dataset_name=dataset_name,
        completeness=round(dims["completeness"], 4),
        validity=round(dims["validity"], 4),
        uniqueness=round(dims["uniqueness"], 4),
        consistency=round(dims["consistency"], 4),
        timeliness=round(dims["timeliness"], 4),
        referential_integrity=round(dims["referential_integrity"], 4),
        pit_eligibility=round(dims["pit_eligibility"], 4),
        composite_score_0_100=composite,
        gate_status=gate,
        critical_failures=crits,
        warnings=warns,
    )
