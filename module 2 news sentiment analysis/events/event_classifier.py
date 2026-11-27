"""Multilabel financial event classification for PSX news.

Transparent, evidence-backed rule engine covering all 15 financial event categories.
Evaluated strictly separately from sentiment classification. Does not train a supervised
event classifier unless verified labelled event examples justify it.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Set, Tuple

EVENT_CATEGORIES: Tuple[str, ...] = (
    "EARNINGS_ANNOUNCEMENT",
    "PROFIT_INCREASE",
    "PROFIT_DECLINE",
    "DIVIDEND_ANNOUNCEMENT",
    "MERGER_ACQUISITION",
    "REGULATORY_DEVELOPMENT",
    "INTEREST_RATE_MONETARY_POLICY",
    "GOVERNMENT_POLICY",
    "CONTRACT_PROJECT",
    "MANAGEMENT_CHANGE",
    "DEBT_FINANCING",
    "LITIGATION_LEGAL_RISK",
    "SECTOR_WIDE_DEVELOPMENT",
    "GENERAL_MARKET_NEWS",
    "OTHER_UNKNOWN",
)

EVENT_PATTERNS: Dict[str, List[Tuple[str, re.Pattern, float]]] = {
    "EARNINGS_ANNOUNCEMENT": [
        ("earnings_release", re.compile(r"\b(?:financial\s+results?|quarterly\s+results?|annual\s+results?|earnings\s+(?:report|release|season|announce|posted|posts)|eps\s+(?:of|at|stood|rises?|falls?)|net\s+(?:profit|earnings|income|loss)\s+(?:of|at|stands|stood|clocked|reaches|reached))\b", re.I), 0.90),
        ("fy_quarter_report", re.compile(r"\b(?:1qfy|2qfy|3qfy|4qfy|9mfy|fy\d{2}|half-?year\s+profit|quarter\s+ended|posts?\s+(?:rs\.?|pkr)\s*[\d.,]+\s*(?:bn|billion|mn|million)\s*(?:profit|loss))\b", re.I), 0.86),
    ],
    "PROFIT_INCREASE": [
        ("profit_up", re.compile(r"\b(?:profit|earnings|net\s+income|pat|bottom\s+line)\s+(?:\w+\s+){0,3}(?:rises?|rose|jumps?|jumped|surges?|surged|grows?|grew|soars?|soared|increases?|increased|climbs?|climbed|doubles?|triples?|up\s+\d+%?|hits?\s+record)\b", re.I), 0.92),
        ("record_profit", re.compile(r"\b(?:record\s+(?:net\s+)?profit|highest-?ever\s+profit|return(?:s|ed)?\s+to\s+profitability|swings?\s+to\s+profit)\b", re.I), 0.90),
    ],
    "PROFIT_DECLINE": [
        ("profit_down", re.compile(r"\b(?:profit|earnings|net\s+income|pat|bottom\s+line)\s+(?:\w+\s+){0,3}(?:falls?|fell|drops?|dropped|declines?|declined|slumps?|slumped|plunges?|plunged|dips?|dipped|shrinks?|shrank|tumbles?|tumbled|down\s+\d+%?|halves?|halved)\b", re.I), 0.92),
        ("net_loss", re.compile(r"\b(?:posts?|reports?|suffers?|incurs?|records?|widens?)\s+(?:a\s+)?(?:net\s+|operating\s+|quarterly\s+|annual\s+)?loss(?:es)?\b", re.I), 0.90),
    ],
    "DIVIDEND_ANNOUNCEMENT": [
        ("dividend_payout", re.compile(r"\b(?:cash\s+dividend|interim\s+dividend|final\s+dividend|dividend\s+of\s+(?:rs\.?|pkr)?\s*\d+|bonus\s+shares?|payout\s+ratio|right\s+shares?|rights\s+issue|stock\s+split|share\s+buyback|buy-?back)\b", re.I), 0.94),
    ],
    "MERGER_ACQUISITION": [
        ("mna", re.compile(r"\b(?:merger|acquisition|acquires?|acquired|acquiring|takeover|buyout|stake\s+sale|sells?\s+\d+%?\s+stake|buys?\s+\d+%?\s+stake|privatisation|privatization|divestment|joint\s+venture|demerger|amalgamation|sell\s+plant\s+and\s+machinery)\b", re.I), 0.90),
    ],
    "REGULATORY_DEVELOPMENT": [
        ("regulators", re.compile(r"\b(?:secp|nepra|ogra|pta|drap|ccp|competition\s+commission|psx\s+(?:notice|warning|suspends?|delist|defaulter)|regulatory\s+(?:approval|action|penalty|fine|framework)|tariff\s+(?:determination|hike|cut|revision)|licensing|show-?cause\s+notice)\b", re.I), 0.88),
    ],
    "INTEREST_RATE_MONETARY_POLICY": [
        ("monetary", re.compile(r"\b(?:monetary\s+policy|policy\s+rate|interest\s+rate|discount\s+rate|mpc\b|kibor|sbp\s+(?:cuts?|hikes?|raises?|keeps?|maintains?|holds?)\s+(?:key\s+)?(?:policy\s+)?rate|state\s+bank\s+(?:cuts?|hikes?|raises?|holds?)|rate\s+(?:cut|hike)\s+of\s+\d+\s*(?:bps|basis\s+points|%))\b", re.I), 0.93),
    ],
    "GOVERNMENT_POLICY": [
        ("fiscal_policy", re.compile(r"\b(?:federal\s+budget|mini-?budget|finance\s+bill|fbr|super\s+tax|tax\s+(?:hike|cut|exemption|policy|measure)|imf\s+(?:programme|program|tranche|review|loan|bailout|approves?|staff-?level)|ecc\b|cabinet\s+approves?|tariff\s+policy|import\s+ban|export\s+subsidy|petrol\s+levy|petroleum\s+levy)\b", re.I), 0.86),
    ],
    "CONTRACT_PROJECT": [
        ("project_deal", re.compile(r"\b(?:signs?\s+(?:an?\s+)?(?:agreement|deal|mou|contract|ppa)|wins?\s+(?:a\s+)?contract|awarded\s+(?:a\s+)?contract|new\s+plant|expansion\s+project|commissioning|commercial\s+operations|cod\b|oil\s+(?:and\s+gas\s+)?discovery|gas\s+discovery|exploration\s+block|solar\s+project|export\s+order)\b", re.I), 0.86),
    ],
    "MANAGEMENT_CHANGE": [
        ("leadership", re.compile(r"\b(?:appoints?\s+(?:new\s+)?(?:ceo|cfo|md|chairman|president|director)|resigns?\s+as\s+(?:ceo|cfo|md|chairman|director)|steps?\s+down|board\s+reshuffle|new\s+chief\s+executive|leadership\s+change)\b", re.I), 0.90),
    ],
    "DEBT_FINANCING": [
        ("financing", re.compile(r"\b(?:sukuk|t-?bills?|pib\b|eurobond|bond\s+issuance|syndicated\s+loan|credit\s+facility|debt\s+restructuring|loan\s+default|circular\s+debt|tfc\b|commercial\s+paper|ipo\b|initial\s+public\s+offering|capital\s+raise|credit\s+rating|moody'?s|fitch|s&p|pacra|vis\s+credit)\b", re.I), 0.87),
    ],
    "LITIGATION_LEGAL_RISK": [
        ("legal", re.compile(r"\b(?:lawsuit|litigation|supreme\s+court|high\s+court|court\s+(?:orders?|restrains?|stays?|dismisses?|fines?)|fia\s+probe|nab\s+inquiry|fraud|embezzlement|penalty|fined|arbitration|legal\s+dispute|injunction)\b", re.I), 0.89),
    ],
    "SECTOR_WIDE_DEVELOPMENT": [
        ("sector_macro", re.compile(r"\b(?:cement\s+(?:dispatches|despatches|sales)|car\s+sales|pama\s+data|urea\s+sales|textile\s+exports|it\s+exports|oil\s+prices|crude\s+oil|opec|petrol\s+price|diesel\s+price|gas\s+shortage|power\s+generation|banking\s+deposits|auto\s+sales|fertilizer\s+offtake|pharma\s+prices)\b", re.I), 0.82),
    ],
    "GENERAL_MARKET_NEWS": [
        ("market_session", re.compile(r"\b(?:kse-?100|kse-?30|psx\s+(?:gains?|falls?|rallies|slips?|rebounds?|closes?|sheds?|adds?|extends?|snaps?|bulls?|bears?)|pakistan\s+stock\s+exchange|benchmark\s+index|stock\s+market|bourse|equities\s+(?:rally|fall|slip|gain)|foreign\s+(?:inflows?|outflows?)|fipi|lipi)\b", re.I), 0.84),
    ],
}


@dataclass
class DetectedEvent:
    event_type: str
    confidence: float
    rule_name: str
    matched_phrase: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class EventClassificationResult:
    event_types: List[str] = field(default_factory=list)
    events: List[DetectedEvent] = field(default_factory=list)
    method: str = "transparent_financial_event_rules_v1"

    def to_dict(self) -> Dict[str, object]:
        return {
            "event_types": self.event_types,
            "events": [e.to_dict() for e in self.events],
            "method": self.method,
        }


class FinancialEventClassifier:
    """Multilabel financial event detector with transparent rule evidence."""

    def classify(self, text: str) -> EventClassificationResult:
        if not text or not text.strip():
            return EventClassificationResult(
                event_types=["OTHER_UNKNOWN"],
                events=[
                    DetectedEvent(
                        event_type="OTHER_UNKNOWN",
                        confidence=0.5,
                        rule_name="empty_text_fallback",
                        matched_phrase="",
                    )
                ],
            )

        detected: List[DetectedEvent] = []
        seen_types: Set[str] = set()

        for category, rules in EVENT_PATTERNS.items():
            for rule_name, pattern, conf in rules:
                m = pattern.search(text)
                if m and category not in seen_types:
                    seen_types.add(category)
                    detected.append(
                        DetectedEvent(
                            event_type=category,
                            confidence=conf,
                            rule_name=rule_name,
                            matched_phrase=m.group(0),
                        )
                    )
                    break

        # Profit increase/decline implies an earnings announcement context if not already tagged
        if ("PROFIT_INCREASE" in seen_types or "PROFIT_DECLINE" in seen_types) and "EARNINGS_ANNOUNCEMENT" not in seen_types:
            detected.append(
                DetectedEvent(
                    event_type="EARNINGS_ANNOUNCEMENT",
                    confidence=0.80,
                    rule_name="implied_from_profit_direction",
                    matched_phrase=detected[0].matched_phrase,
                )
            )
            seen_types.add("EARNINGS_ANNOUNCEMENT")

        if not detected:
            detected.append(
                DetectedEvent(
                    event_type="OTHER_UNKNOWN",
                    confidence=0.60,
                    rule_name="no_specific_financial_event_matched",
                    matched_phrase="",
                )
            )

        detected.sort(key=lambda e: (-e.confidence, e.event_type))
        return EventClassificationResult(
            event_types=[e.event_type for e in detected],
            events=detected,
        )


def evaluate_event_classifier(
    samples: Iterable[Tuple[str, Set[str]]],
    classifier: FinancialEventClassifier | None = None,
) -> Dict[str, object]:
    """Evaluate multilabel event detection separately from sentiment classification.

    Computes exact-match accuracy, micro F1, macro F1, and per-event precision/recall/F1.
    """
    clf = classifier or FinancialEventClassifier()
    pairs = list(samples)
    if not pairs:
        return {"sample_size": 0, "micro_f1": None, "macro_f1": None, "per_event": {}}

    tp: Dict[str, int] = {}
    fp: Dict[str, int] = {}
    fn: Dict[str, int] = {}
    exact_matches = 0
    all_labels: Set[str] = set()

    for text, gold_set in pairs:
        pred_set = set(clf.classify(text).event_types)
        gold_norm = {g.upper() for g in gold_set}
        if pred_set == gold_norm:
            exact_matches += 1
        all_labels |= pred_set | gold_norm
        for lbl in pred_set | gold_norm:
            if lbl in pred_set and lbl in gold_norm:
                tp[lbl] = tp.get(lbl, 0) + 1
            elif lbl in pred_set:
                fp[lbl] = fp.get(lbl, 0) + 1
            else:
                fn[lbl] = fn.get(lbl, 0) + 1

    per_event: Dict[str, Dict[str, float]] = {}
    f1_list: List[float] = []
    tot_tp = sum(tp.values())
    tot_fp = sum(fp.values())
    tot_fn = sum(fn.values())

    for lbl in sorted(all_labels):
        c_tp, c_fp, c_fn = tp.get(lbl, 0), fp.get(lbl, 0), fn.get(lbl, 0)
        prec = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
        rec = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        per_event[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": c_tp + c_fn,
        }
        if (c_tp + c_fn) > 0:
            f1_list.append(f1)

    micro_p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    micro_r = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0
    macro_f1 = sum(f1_list) / len(f1_list) if f1_list else 0.0

    return {
        "sample_size": len(pairs),
        "exact_match_accuracy": round(exact_matches / len(pairs), 4),
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "per_event": per_event,
    }
