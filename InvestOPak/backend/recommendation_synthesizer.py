"""
Deterministic Quantitative Recommendation Synthesizer (FYP1 Final — Scientifically Corrected).

Synthesizes calibrated multi-horizon forecast probabilities, investment risk,
market/sector context, and unified conflict signals into deterministic
investment decisions: BUY, HOLD, WAIT, SELL, AVOID, ABSTAIN, or INSUFFICIENT EVIDENCE.

Note: All thresholds and weights below are explicit heuristic decision guardrails
(not empirically optimal learned parameters) designed for risk-adjusted transparency.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


HORIZON_TARGET_DEFS = {
    "5d": "3-class 5-trading-day forward return (Bullish > +2.0%, Neutral [-2.0%, +2.0%], Bearish < -2.0%)",
    "10d": "3-class 10-trading-day forward return (Bullish > +2.5%, Neutral [-2.5%, +2.5%], Bearish < -2.5%)",
    "20d": "2-class 20-trading-day forward return (Up > 0.0%, Down/Flat <= 0.0%)",
}

RISK_TOLERANCE_PROFILES = {
    "conservative": {"buy_shift": 6.0, "risk_mult": 1.5, "abstain_on_high_risk": True},
    "balanced": {"buy_shift": 0.0, "risk_mult": 1.0, "abstain_on_high_risk": False},
    "aggressive": {"buy_shift": -3.0, "risk_mult": 0.5, "abstain_on_high_risk": False},
}


def synthesize_recommendation(
    ticker: str,
    as_of_date: Optional[str] = None,
    horizon: str = "10d",
    is_holding: bool = False,
    risk_tolerance: str = "balanced",
    forecasts: Optional[Dict[str, Any]] = None,
    risk_assessment: Optional[Dict[str, Any]] = None,
    sector_context: Optional[Dict[str, Any]] = None,
    conflicts_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Produce deterministic investment recommendation with explicit heuristic guardrails."""
    h = (horizon or "10d").lower()
    if h not in ("5d", "10d", "20d"):
        h = "10d"

    rt = (risk_tolerance or "balanced").lower()
    if rt not in RISK_TOLERANCE_PROFILES:
        rt = "balanced"
    profile = RISK_TOLERANCE_PROFILES[rt]

    ts = as_of_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    fc = forecasts or {}
    risk = risk_assessment or {}
    sec = sector_context or {}
    conf_rep = conflicts_report or {}
    all_conflicts = conf_rep.get("conflicts") or []

    # Filter conflicts relevant to selected horizon
    relevant_conflicts = [
        c for c in all_conflicts
        if c.get("horizon") in (h, "all", "short_term") or h in str(c.get("horizon") or "")
    ]

    h_fc = fc.get(h) if isinstance(fc.get(h), dict) else None
    guardrails: List[Dict[str, str]] = []
    reasoning: List[str] = []

    # 1. Data sufficiency & abstention gates
    if not h_fc or h_fc.get("status") == "unavailable" or not h_fc.get("probabilities"):
        return {
            "ticker": ticker.upper(),
            "as_of_date": ts,
            "horizon": h,
            "horizon_target_definition": HORIZON_TARGET_DEFS[h],
            "is_holding": is_holding,
            "risk_tolerance": rt,
            "action": "INSUFFICIENT EVIDENCE",
            "conviction": "None",
            "composite_score": None,
            "guardrails_triggered": [{"id": "missing_horizon_forecast", "detail": f"Calibrated {h.upper()} forecast is unavailable."}],
            "reasoning": [f"Cannot issue a quantitative decision because the {h.upper()} forecast is unavailable."],
            "methodology_note": "Deterministic heuristic decision synthesizer; abstains when primary horizon probabilities are missing.",
        }

    if risk.get("insufficient_history") or risk.get("status") == "insufficient_data" or risk.get("risk_classification") == "Unavailable":
        return {
            "ticker": ticker.upper(),
            "as_of_date": ts,
            "horizon": h,
            "horizon_target_definition": HORIZON_TARGET_DEFS[h],
            "is_holding": is_holding,
            "risk_tolerance": rt,
            "action": "INSUFFICIENT EVIDENCE",
            "conviction": "None",
            "composite_score": None,
            "guardrails_triggered": [{"id": "insufficient_risk_history", "detail": "Insufficient price history (<20 sessions) for reliable risk bounds."}],
            "reasoning": ["Insufficient trading history (<20 sessions) to compute risk-adjusted decision bounds."],
            "methodology_note": "Deterministic heuristic decision synthesizer; abstains when risk history is insufficient.",
        }

    probs: Dict[str, float] = h_fc["probabilities"]
    if h == "20d":
        p_bull = float(probs.get("Up", 0.0))
        p_bear = float(probs.get("Down/Flat", 0.0))
        p_neut = 0.0
        min_top_prob = 0.54
    else:
        p_bull = float(probs.get("Bullish", 0.0))
        p_bear = float(probs.get("Bearish", 0.0))
        p_neut = float(probs.get("Neutral", 0.0))
        min_top_prob = 0.38

    directional_edge = p_bull - p_bear
    top_prob = max(p_bull, p_bear, p_neut)
    sorted_p = sorted([p_bull, p_bear, p_neut] if h != "20d" else [p_bull, p_bear], reverse=True)
    prob_margin = sorted_p[0] - sorted_p[1] if len(sorted_p) > 1 else sorted_p[0]

    # Liquidity abstention gate
    r_metrics = risk.get("metrics") or {}
    zv_pct = r_metrics.get("zero_volume_ratio_60d_pct")
    zero_vol_ratio = (float(zv_pct) / 100.0) if zv_pct is not None else float(risk.get("zero_volume_ratio_60d") or 0.0)
    med_turnover_raw = r_metrics.get("median_turnover_20d_pkr") if r_metrics.get("median_turnover_20d_pkr") is not None else risk.get("median_turnover_20d_pkr")
    med_turnover = float(med_turnover_raw or 0.0)
    if zero_vol_ratio >= 0.35 or med_turnover <= 0.0:
        guardrails.append({
            "id": "severe_illiquidity_abstain",
            "detail": f"60D zero-volume ratio ({zero_vol_ratio:.2f}) or zero 20D turnover impairs executable liquidity.",
        })
        return {
            "ticker": ticker.upper(),
            "as_of_date": ts,
            "horizon": h,
            "horizon_target_definition": HORIZON_TARGET_DEFS[h],
            "is_holding": is_holding,
            "risk_tolerance": rt,
            "action": "ABSTAIN",
            "conviction": "None",
            "composite_score": round(directional_edge * 100.0, 2),
            "forecast_probabilities": probs,
            "risk_classification": risk.get("risk_classification"),
            "risk_score": risk.get("heuristic_risk_score") if risk.get("heuristic_risk_score") is not None else risk.get("risk_score"),
            "guardrails_triggered": guardrails,
            "reasoning": ["Abstaining due to severe illiquidity / suspended trading risk."],
            "methodology_note": "Deterministic heuristic decision synthesizer with liquidity abstention guardrail.",
        }

    # 2. Heuristic composite score (-100 to +100)
    score = directional_edge * 100.0

    # Risk adjustment: ALWAYS reduces directional conviction toward 0 (never amplifies bearishness!)
    raw_r_score = risk.get("heuristic_risk_score") if risk.get("heuristic_risk_score") is not None else risk.get("risk_score")
    risk_score = float(raw_r_score if raw_r_score is not None else 50.0)
    risk_cls = str(risk.get("risk_classification") or "Moderate")

    if profile["abstain_on_high_risk"] and risk_cls == "High" and not is_holding:
        guardrails.append({"id": "conservative_high_risk_abstain", "detail": "Conservative profile avoids/abstains on High-risk assets."})
        return {
            "ticker": ticker.upper(),
            "as_of_date": ts,
            "horizon": h,
            "horizon_target_definition": HORIZON_TARGET_DEFS[h],
            "is_holding": is_holding,
            "risk_tolerance": rt,
            "action": "AVOID",
            "conviction": "Moderate",
            "composite_score": 0.0,
            "forecast_probabilities": probs,
            "risk_classification": risk_cls,
            "risk_score": risk_score,
            "guardrails_triggered": guardrails,
            "reasoning": ["Conservative risk tolerance excludes High-risk assets for new capital."],
            "methodology_note": "Deterministic heuristic decision synthesizer with conservative risk-tolerance guardrail.",
        }

    base_risk_pen = 12.0 if (risk_cls == "High" or risk_score >= 75.0) else (6.0 if (risk_cls == "Elevated" or risk_score >= 55.0) else 0.0)
    risk_pen = base_risk_pen * profile["risk_mult"]
    if risk_pen > 0:
        if score > 0:
            score = max(0.0, score - risk_pen)
        elif score < 0:
            score = min(0.0, score + risk_pen)
        guardrails.append({"id": "risk_conviction_dampening", "detail": f"{risk_cls} risk ({rt}) dampened directional conviction by {risk_pen:.1f} pts toward neutral."})

    # Relevant-horizon conflict penalty (also dampens toward 0)
    n_high = sum(1 for c in relevant_conflicts if c.get("severity") == "high")
    n_warn = sum(1 for c in relevant_conflicts if c.get("severity") == "warning")
    conflict_penalty = min(20.0, n_high * 8.0 + n_warn * 4.0)
    if conflict_penalty > 0:
        if score > 0:
            score = max(0.0, score - conflict_penalty)
        elif score < 0:
            score = min(0.0, score + conflict_penalty)
        guardrails.append({"id": "conflict_dampening", "detail": f"{n_high} high / {n_warn} warning horizon-relevant conflicts dampened conviction by {conflict_penalty:.1f} pts."})

    # 3. Ambiguity abstention gate
    if prob_margin < 0.05 and (n_high + n_warn) >= 2 and abs(score) < 6.0:
        guardrails.append({
            "id": "near_tie_with_conflicts_abstain",
            "detail": f"Calibrated probability margin ({prob_margin*100:.1f}%) is near-tie with {n_high + n_warn} active conflicts.",
        })
        return {
            "ticker": ticker.upper(),
            "as_of_date": ts,
            "horizon": h,
            "horizon_target_definition": HORIZON_TARGET_DEFS[h],
            "is_holding": is_holding,
            "risk_tolerance": rt,
            "action": "ABSTAIN",
            "conviction": "Low",
            "composite_score": round(score, 2),
            "forecast_probabilities": probs,
            "risk_classification": risk_cls,
            "risk_score": risk_score,
            "conflict_count": len(relevant_conflicts),
            "guardrails_triggered": guardrails,
            "reasoning": ["Near-tie calibrated probabilities combined with multiple cross-signal conflicts; abstaining."],
            "methodology_note": "Deterministic heuristic decision synthesizer; abstains on ambiguous near-tie probabilities with conflicts.",
        }

    # 4. Deterministic action mapping (heuristic thresholds)
    buy_threshold = (12.0 if risk_cls in ("Elevated", "High") else 8.0) + profile["buy_shift"]
    bear_threshold = -8.0

    neutral_dominant = (h != "20d") and (p_neut > p_bull) and (p_neut >= p_bear)
    if neutral_dominant and score >= buy_threshold:
        guardrails.append({"id": "neutral_dominant_no_buy", "detail": f"Neutral ({p_neut*100:.1f}%) is the dominant class; suppressing BUY."})

    if score >= buy_threshold and p_bull > p_bear and not neutral_dominant and top_prob >= min_top_prob:
        action = "BUY"
        conviction = "High" if score >= 22.0 and risk_cls in ("Low", "Moderate") else "Moderate"
        reasoning.append(f"{h.upper()} calibrated Bullish probability ({p_bull*100:.1f}%) exceeds Bearish ({p_bear*100:.1f}%), clearing {rt} threshold ({buy_threshold:.1f} pts).")
    elif score <= bear_threshold and p_bear > p_bull:
        action = "SELL" if is_holding else "AVOID"
        conviction = "High" if score <= -20.0 else "Moderate"
        reasoning.append(
            f"{h.upper()} Bearish probability ({p_bear*100:.1f}%) dominates Bullish ({p_bull*100:.1f}%); "
            + ("recommending SELL for existing position." if is_holding else "recommending AVOID for new capital.")
        )
    else:
        action = "HOLD" if is_holding else "WAIT"
        conviction = "Low" if abs(score) < 5.0 else "Moderate"
        reasoning.append(
            f"Net risk-adjusted score ({score:+.1f}) falls within neutral/mixed band [{bear_threshold:.1f}, {buy_threshold:.1f}]; "
            + ("maintaining HOLD on existing position." if is_holding else "recommending WAIT (no new entry).")
        )

    if risk_cls in ("Elevated", "High"):
        reasoning.append(f"Investment risk is {risk_cls} (score {risk_score:.1f}/100), constraining aggressive positioning.")
    if len(relevant_conflicts) > 0:
        reasoning.append(f"Detected {len(relevant_conflicts)} horizon-relevant conflict(s) ({n_high} high, {n_warn} warning).")

    return {
        "ticker": ticker.upper(),
        "as_of_date": ts,
        "horizon": h,
        "horizon_target_definition": HORIZON_TARGET_DEFS[h],
        "is_holding": is_holding,
        "risk_tolerance": rt,
        "action": action,
        "conviction": conviction,
        "composite_score": round(score, 2),
        "directional_edge_pct": round(directional_edge * 100.0, 2),
        "forecast_probabilities": probs,
        "risk_classification": risk_cls,
        "risk_score": risk_score,
        "conflict_count": len(relevant_conflicts),
        "severity_counts": {"high": n_high, "warning": n_warn},
        "guardrails_triggered": guardrails,
        "reasoning": reasoning,
        "methodology_note": (
            "Heuristic rule-based synthesizer combining calibrated forecast probabilities, "
            "investment risk classification, user risk tolerance, liquidity gates, and horizon-relevant conflict dampening."
        ),
    }
