"""Deterministic + contextual PSX company & ticker matcher.

Features:
- Matches canonical names, aliases, historical tickers, and explicit PSX ticker notation.
- Strictly guards against ambiguous tickers (e.g., `OIL`, `GAS`, `NET`, `POWER`, `UNITY`, `PACE`)
  so ordinary English mentions never produce spurious ticker links.
- Distinguishes headline mentions vs body mentions, supports multi-company articles,
  and extracts exact text evidence spans.
- Classifies overall article scope: COMPANY_SPECIFIC, SECTOR_WIDE, or MARKET_WIDE.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

from .ticker_mapper import AMBIGUOUS_SYMBOLS, PSXTickerMapper

# Explicit stock notation: "(PSX: OGDC)", "PSX:LUCK", "$HBL", "(OGDC)" in financial context
EXPLICIT_TICKER_RE = re.compile(
    r"(?:\b(?:PSX|KSE)\s*:\s*([A-Z]{2,8})\b|\$([A-Z]{2,8})\b|\(([A-Z]{3,7})\))"
)

# Financial context cues required when matching bare uppercase tickers
EQUITY_CONTEXT_RE = re.compile(
    r"\b(?:psx|kse-?100|kse|stock|stocks|share|shares|equity|equities|dividend|eps|earnings|"
    r"profit|loss|revenue|quarter|quarterly|annual|payout|bonus|board|agm|results|brokerage|"
    r"valuation|market\s+cap|scrip|scrips|bourse|listed|trading|volume|rally|selloff)\b",
    flags=re.IGNORECASE,
)

# Sector keyword rules for SECTOR_WIDE classification
SECTOR_PATTERNS: Dict[str, re.Pattern] = {
    "Commercial Banks": re.compile(
        r"\b(?:banking\s+sector|commercial\s+banks|islamic\s+banks|bank\s+deposits|advances|adr\s+tax|sbp\s+policy\s+rate|kibor)\b",
        re.IGNORECASE,
    ),
    "Oil & Gas Exploration & Marketing": re.compile(
        r"\b(?:oil\s+and\s+gas|petroleum\s+prices|petrol\s+price|diesel\s+price|crude\s+oil|opec|refineries|circular\s+debt|gas\s+tariff|lng|ogra)\b",
        re.IGNORECASE,
    ),
    "Cement": re.compile(r"\b(?:cement\s+sector|cement\s+despatches|cement\s+dispatches|cement\s+sales|cement\s+prices|clinker)\b", re.IGNORECASE),
    "Fertilizer": re.compile(r"\b(?:fertilizer\s+sector|urea\s+sales|urea\s+prices|dap\s+sales|feedstock\s+gas|nfml)\b", re.IGNORECASE),
    "Power Generation & Distribution": re.compile(r"\b(?:power\s+sector|ipps?|nepra|electricity\s+tariff|power\s+generation|circular\s+debt|discos?)\b", re.IGNORECASE),
    "Pharmaceuticals": re.compile(r"\b(?:pharma\s+sector|pharmaceutical\s+industry|drug\s+prices|drap|medicine\s+prices)\b", re.IGNORECASE),
    "Automobile Assembler": re.compile(r"\b(?:auto\s+sector|car\s+sales|pama|automobile\s+industry|tractor\s+sales|ev\s+policy)\b", re.IGNORECASE),
    "Automobile Parts & Accessories": re.compile(r"\b(?:tyre\s+industry|tyre\s+makers|auto\s+parts|rubber\s+tyres)\b", re.IGNORECASE),
    "Technology & Communication": re.compile(r"\b(?:it\s+exports|tech\s+sector|software\s+exports|telecom\s+sector|pta|5g\s+spectrum)\b", re.IGNORECASE),
    "Textile Composite": re.compile(r"\b(?:textile\s+exports|textile\s+sector|aptma|cotton\s+crop|spinning\s+mills)\b", re.IGNORECASE),
    "Engineering": re.compile(r"\b(?:steel\s+sector|rebar\s+prices|steel\s+industry|flat\s+steel)\b", re.IGNORECASE),
    "Gold & Forex / Macro": re.compile(r"\b(?:gold\s+price|bullion|rupee|pkr|usd|forex\s+reserves|imf|inflation|cpi|gdp|current\s+account|monetary\s+policy|state\s+bank|sbp|fbr|budget)\b", re.IGNORECASE),
}

MARKET_WIDE_RE = re.compile(
    r"\b(?:psx|pakistan\s+stock\s+exchange|kse-?100|kse-?30|benchmark\s+index|stock\s+market|"
    r"market\s+watch|stocks|shares|equities|bourse|index|sbp|imf|monetary\s+policy|policy\s+rate|"
    r"interest\s+rate|inflation|budget|fbr|economy|rupee|forex|reserves|current\s+account|t-?bills?)\b",
    re.IGNORECASE,
)

# Pakistani banks, utilities and the airline field "department" sports teams (HBL, NBP, UBL, KESC,
# PIA, WAPDA) and sponsor leagues ("HBL PSL"). In a sports story the company name is a team name,
# not company news, so links are dropped unless the text is also clearly financial.
SPORTS_CONTEXT_RE = re.compile(
    r"\b(?:cricket|psl\w*|t20|odi|test\s+match|wickets?|innings|batsm[ae]n|bowl(?:er|ing)|trophy|"
    r"football|hockey|squash|league|tournament|ppfl|quaid|fc|goals?|semi-?final|final|"
    r"defeats?|defeated|beat|beats|thrash(?:ed)?|outclass(?:ed)?|stun(?:s|ned)?|pummel|"
    r"clinch(?:es|ed)?|squad|players?|captain|coach|championship|cup)\b",
    re.IGNORECASE,
)
STRONG_FINANCE_RE = re.compile(
    r"\b(?:shares?|stock|psx|kse|dividend|eps|earnings|revenue|net\s+profit|profit\s+after\s+tax|"
    r"privati[sz]ation|ipo|acquisition|merger|stake|deposits|advances|loan|financing|rs\.?\s?\d|"
    r"billion|million|quarter|results)\b",
    re.IGNORECASE,
)

# Short names that are ambiguous OUTSIDE a given context: alias -> (ticker, required context regex).
# "IMC" is Indus Motor Company in car news but the Islamabad Metropolitan Corporation elsewhere.
CONTEXT_REQUIRED_ALIASES: Dict[str, Tuple[str, re.Pattern]] = {
    "imc": ("INDU", re.compile(r"\b(?:motors?|toyota|corolla|yaris|fortuner|hilux|cars?|vehicles?|"
                               r"auto(?:mobile)?s?|car\s+import)\b", re.IGNORECASE)),
}
# "PIA-style reforms", "OGDC-like model": the name describes something else.
DESCRIPTIVE_USE_RE = re.compile(r"^[\s-]+(?:style|like|model|type|esque)\b", re.IGNORECASE)
# "former PSO MD", "ex-HBL chief": a person's past employer, not news about the company.
FORMER_EMPLOYEE_BEFORE_RE = re.compile(r"\b(?:former|ex)[\s-]+$", re.IGNORECASE)
ROLE_AFTER_RE = re.compile(r"^[\s-]+(?:md|ceo|cfo|chairman|chief|head|official|officials|employee|"
                           r"president|director|executive|boss)\b", re.IGNORECASE)

# Tickers / short names that are never ordinary English words, so they can be matched in ANY case.
# Needed because ~97% of historical headlines were rebuilt from URL slugs in sentence case
# ("Govt appoints ... as Pso chairman", "Nbp posts profit"), which the uppercase-only rule missed.
# Deliberately excluded: BOP (balance of payments), ISL (Indian Super League), PIA (airline is not
# the listed entity), POL, PTC, APL, AGP, DCR, SYS (ordinary words or other meanings).
CASE_INSENSITIVE_SAFE_TICKERS: Dict[str, str] = {
    "pso": "PSO", "nbp": "NBP", "hbl": "HBL", "ubl": "UBL", "mcb": "MCB", "ogdc": "OGDC",
    "ogdcl": "OGDC", "ppl": "PPL", "ffc": "FFC", "ffbl": "FFC", "kel": "KEL", "kesc": "KEL",
    "sngpl": "SNGP", "sngp": "SNGP", "ssgc": "SSGC", "ssgcl": "SSGC", "efert": "EFERT",
    "hubco": "HUBC", "hubc": "HUBC", "ptcl": "PTC", "psmc": "PSMC", "nrl": "NRL", "prl": "PRL",
    "atrl": "ATRL", "bafl": "BAFL", "bahl": "BAHL", "mebl": "MEBL", "akbl": "AKBL", "fccl": "FCCL",
    "dgkc": "DGKC", "mlcf": "MLCF", "pioc": "PIOC", "kapco": "KAPCO", "epcl": "EPCL", "mpcl": "MARI",
    "trg": "TRG", "searl": "SEARL", "luck": "LUCK", "lotchem": "LOTCHEM", "hascol": "HASCOL",
    "byco": "CNERGY", "cnergyico": "CNERGY", "netsol": "NETSOL", "interloop": "ILP",
}


@dataclass
class CompanyMatch:
    ticker: str
    company_name: str
    sector: str
    relevance: str            # PRIMARY, SECONDARY, INCIDENTAL
    confidence: float
    match_type: str           # "company_alias", "explicit_ticker", "contextual_ticker", "historical_ticker"
    matched_text: str
    evidence_span: str
    in_headline: bool
    mention_count: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class EntityLinkResult:
    companies: List[CompanyMatch] = field(default_factory=list)
    sectors: List[str] = field(default_factory=list)
    scope: str = "OTHER"      # COMPANY_SPECIFIC, SECTOR_WIDE, MARKET_WIDE, OTHER

    def to_dict(self) -> Dict[str, object]:
        return {
            "companies": [c.to_dict() for c in self.companies],
            "sectors": self.sectors,
            "scope": self.scope,
        }


class PSXCompanyMatcher:
    """High-precision, boundary-aware PSX company and ticker linker."""

    def __init__(self, mapper: Optional[PSXTickerMapper] = None) -> None:
        self.mapper = mapper or PSXTickerMapper()
        self._compiled_alias_patterns: List[Tuple[str, str, re.Pattern]] = []
        self._compiled_unambiguous_tickers: Dict[str, re.Pattern] = {}
        self._compile_patterns()

    def _compile_patterns(self) -> None:
        # Compile alias patterns sorted longest-first for unambiguous matching
        alias_items: List[Tuple[str, str]] = []
        for alias, ticker in self.mapper.alias_to_ticker.items():
            # Skip bare short aliases that are ambiguous words
            if len(alias) <= 3 and alias.upper() in AMBIGUOUS_SYMBOLS:
                continue
            if " " not in alias and alias.upper() in AMBIGUOUS_SYMBOLS:
                continue
            alias_items.append((alias, ticker))

        alias_items.sort(key=lambda x: len(x[0]), reverse=True)
        for alias, ticker in alias_items:
            pat = re.compile(r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?![A-Za-z0-9])", re.IGNORECASE)
            self._compiled_alias_patterns.append((alias, ticker, pat))

        # Compile uppercase ticker patterns for non-ambiguous tickers (>= 4 chars or well-known KSE-100)
        for sym, entry in self.mapper.entries.items():
            if len(sym) >= 3:
                self._compiled_unambiguous_tickers[sym] = re.compile(
                    r"(?<![A-Za-z0-9])" + re.escape(sym) + r"(?![A-Za-z0-9])"
                )

    @staticmethod
    def _extract_snippet(text: str, start: int, end: int, radius: int = 80) -> str:
        lo = max(0, start - radius)
        hi = min(len(text), end + radius)
        return text[lo:hi].strip()

    def match_article(
        self,
        headline: str,
        body: str = "",
        existing_tickers: Optional[List[str]] = None,
    ) -> EntityLinkResult:
        hl = headline or ""
        bd = body or ""
        full_text = f"{hl}. {bd}".strip(". ").strip() if bd else hl
        has_equity_context = bool(EQUITY_CONTEXT_RE.search(full_text))

        # Sports story about a department team ("Pia defeat hbl in football league", "HBL PSL"):
        # not company news unless clearly financial ("HBL renews PSL sponsorship for Rs2 billion").
        if SPORTS_CONTEXT_RE.search(full_text) and len(STRONG_FINANCE_RE.findall(full_text)) < 2:
            return EntityLinkResult(companies=[], sectors=[], scope="OTHER")

        # ticker -> best match accumulation (tracks matched spans to prevent overlapping alias double-counting)
        hits: Dict[str, Dict[str, object]] = {}

        def _register(
            ticker: str,
            match_type: str,
            matched_text: str,
            span_text: str,
            in_headline: bool,
            base_conf: float,
            spans: Optional[List[Tuple[int, int]]] = None,
        ) -> None:
            resolved = self.mapper.resolve_ticker(ticker)
            if not resolved:
                return
            entry = self.mapper.get_entry(resolved)
            if not entry:
                return
            new_spans = list(spans or [])
            cur = hits.get(resolved)
            if cur is None:
                hits[resolved] = {
                    "ticker": resolved,
                    "company_name": entry.company_name or resolved,
                    "sector": entry.sector,
                    "match_type": match_type,
                    "matched_text": matched_text,
                    "evidence_span": span_text,
                    "in_headline": in_headline,
                    "spans": new_spans,
                    "mention_count": max(1, len(new_spans)),
                    "base_conf": base_conf,
                }
            else:
                existing_spans: List[Tuple[int, int]] = cur["spans"]  # type: ignore[assignment]
                added = 0
                for s_lo, s_hi in new_spans:
                    if not any(max(s_lo, e_lo) < min(s_hi, e_hi) for e_lo, e_hi in existing_spans):
                        existing_spans.append((s_lo, s_hi))
                        added += 1
                cur["mention_count"] = max(len(existing_spans), int(cur["mention_count"]) + (0 if new_spans else 1))
                cur["in_headline"] = bool(cur["in_headline"]) or in_headline
                if base_conf > float(cur["base_conf"]):
                    cur["base_conf"] = base_conf
                    cur["match_type"] = match_type
                    cur["matched_text"] = matched_text
                    cur["evidence_span"] = span_text

        # 1. Explicit ticker notation: PSX:OGDC, $HBL, (LUCK)
        for m in EXPLICIT_TICKER_RE.finditer(full_text):
            raw_sym = (m.group(1) or m.group(2) or m.group(3) or "").upper()
            resolved = self.mapper.resolve_ticker(raw_sym)
            if resolved:
                # If inside plain parentheses like (OIL), still require equity context for ambiguous symbols
                is_paren_only = bool(m.group(3)) and not (m.group(1) or m.group(2))
                # "Pakistan Stock Exchange (PSX)" names the market, not the listed company PSX.
                if is_paren_only and resolved in ("PSX", "KSE") and re.search(
                        r"stock\s+exchange\s*$", full_text[max(0, m.start() - 30):m.start()], re.IGNORECASE):
                    continue
                if is_paren_only and raw_sym in AMBIGUOUS_SYMBOLS and not has_equity_context:
                    continue
                in_hl = m.start() < len(hl)
                mtype = "historical_ticker" if resolved != raw_sym else "explicit_ticker"
                _register(
                    resolved,
                    mtype,
                    m.group(0),
                    self._extract_snippet(full_text, m.start(), m.end()),
                    in_hl,
                    0.96 if not is_paren_only else 0.90,
                    spans=[(m.start(), m.end())],
                )

        # 2. Company name / curated alias matching (highest semantic precision)
        for alias, ticker, pat in self._compiled_alias_patterns:
            # Never match generic "pakistan stock exchange" as ticker PSX unless explicit corporate entity "limited"
            if ticker == "PSX" and "limited" not in alias:
                continue
            matches = [m for m in pat.finditer(full_text)
                       if not DESCRIPTIVE_USE_RE.match(full_text[m.end():m.end() + 12])]
            if not matches:
                continue
            in_hl = any(m.start() < len(hl) for m in matches)
            first = matches[0]
            # Longer multi-word alias gets higher confidence
            conf = 0.95 if (" " in alias or len(alias) >= 7) else 0.88
            _register(
                ticker,
                "company_alias",
                first.group(0),
                self._extract_snippet(full_text, first.start(), first.end()),
                in_hl,
                conf,
                spans=[(m.start(), m.end()) for m in matches],
            )

        # 3a. Case-insensitive match for tickers that are never English words (see constant above).
        #     "luck" is only accepted with equity context because "luck" is also an English word.
        for m in re.finditer(r"(?<![A-Za-z0-9])([A-Za-z]{3,9})(?![A-Za-z0-9])", full_text):
            sym = CASE_INSENSITIVE_SAFE_TICKERS.get(m.group(1).lower())
            if not sym or (sym == "LUCK" and not has_equity_context):
                continue
            if DESCRIPTIVE_USE_RE.match(full_text[m.end():m.end() + 12]):
                continue
            _register(sym, "safe_ticker_any_case", m.group(1),
                      self._extract_snippet(full_text, m.start(), m.end()),
                      m.start() < len(hl), 0.86, spans=[(m.start(), m.end())])

        # 3b. Aliases that need context (IMC = Indus Motor only in car/auto news)
        for alias, (sym, ctx_re) in CONTEXT_REQUIRED_ALIASES.items():
            if not ctx_re.search(full_text):
                continue
            for m in re.finditer(r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?![A-Za-z0-9])", full_text, re.IGNORECASE):
                _register(sym, "context_alias", m.group(0), self._extract_snippet(full_text, m.start(), m.end()),
                          m.start() < len(hl), 0.85, spans=[(m.start(), m.end())])

        # 3. Bare uppercase ticker matching ONLY when strict financial/equity context exists
        if has_equity_context:
            # Find uppercase tokens of length 3-7 in original-case text
            for m in re.finditer(r"(?<![A-Za-z0-9])([A-Z]{3,7})(?![A-Za-z0-9])", full_text):
                tok = m.group(1)
                resolved = self.mapper.resolve_ticker(tok)
                if not resolved:
                    continue
                # Never match plain English words in ALL-CAPS headlines unless unambiguous PSX ticker
                hl_is_all_caps = len(hl) >= 10 and hl.isupper()
                if tok in AMBIGUOUS_SYMBOLS and (hl_is_all_caps or len(tok) <= 3):
                    iconic_psx = {"HBL", "UBL", "MCB", "PSO", "PPL", "NBP", "FFC", "KEL", "POL", "NRL", "PRL", "MTL", "ABL", "BOP", "AGP", "APL", "TRG", "DCR", "TGL", "ILP", "NML", "NCL", "ISL", "PTC", "FFL"}
                    if hl_is_all_caps or tok not in iconic_psx:
                        continue
                in_hl = m.start() < len(hl)
                _register(
                    resolved,
                    "contextual_ticker",
                    tok,
                    self._extract_snippet(full_text, m.start(), m.end()),
                    in_hl,
                    0.82 if tok not in AMBIGUOUS_SYMBOLS else 0.76,
                    spans=[(m.start(), m.end())],
                )

        # 4. Validate pre-existing tickers from source metadata only if actually present in text
        if existing_tickers:
            for raw_t in existing_tickers:
                resolved = self.mapper.resolve_ticker(raw_t)
                if resolved and resolved not in hits:
                    # Only include if ticker or company name actually appears in text (never fabricate)
                    entry = self.mapper.get_entry(resolved)
                    if entry and (
                        re.search(rf"\b{re.escape(resolved)}\b", full_text, re.IGNORECASE)
                        or (entry.company_name and entry.company_name.split()[0].lower() in full_text.lower())
                    ):
                        _register(resolved, "metadata_verified", raw_t, hl[:160], True, 0.80)

        # 4b. Overlapping names: in "Bank AL Habib Bank", "bank al habib" (BAHL) and "habib bank"
        #     (HBL) share words. If every span of one company overlaps a LONGER span of another
        #     company, the shorter match is a spurious reading of the same words.
        def _inside(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
            return max(a[0], b[0]) < min(a[1], b[1]) and (b[1] - b[0]) > (a[1] - a[0])
        for t in list(hits):
            spans_t = hits[t]["spans"]
            if spans_t and any(
                all(any(_inside(a, b) for b in hits[o]["spans"]) for a in spans_t)
                for o in hits if o != t and hits[o]["spans"]
            ):
                del hits[t]
        # "HBL PMI" / "HBL manufacturing PMI" is an economy-wide indicator HBL publishes: market news.
        if "HBL" in hits and re.search(r"\bpmi\b", full_text, re.IGNORECASE):
            del hits["HBL"]

        # 5. Compute relevance tier (PRIMARY / SECONDARY / INCIDENTAL)
        company_matches: List[CompanyMatch] = []
        total_companies = len(hits)
        for info in hits.values():
            in_hl = bool(info["in_headline"])
            mc = int(info["mention_count"])
            conf = float(info["base_conf"])
            spans_i = info["spans"] or []
            only_former = bool(spans_i) and all(
                FORMER_EMPLOYEE_BEFORE_RE.search(full_text[max(0, a - 12):a])
                and ROLE_AFTER_RE.match(full_text[b:b + 20]) for a, b in spans_i)
            if only_former:
                # past employer of a person in the story: keep the link for audit, never PRIMARY
                company_matches.append(CompanyMatch(
                    ticker=str(info["ticker"]), company_name=str(info["company_name"]),
                    sector=str(info["sector"]), relevance="INCIDENTAL", confidence=round(min(conf, 0.6), 4),
                    match_type=str(info["match_type"]), matched_text=str(info["matched_text"]),
                    evidence_span=str(info["evidence_span"]), in_headline=in_hl, mention_count=mc))
                continue

            if in_hl and total_companies <= 2:
                relevance = "PRIMARY"
                conf = min(0.99, conf + 0.03)
            elif in_hl or mc >= 3:
                relevance = "PRIMARY" if (in_hl and mc >= 1) else "SECONDARY"
            elif mc == 2 or total_companies <= 3:
                relevance = "SECONDARY"
            else:
                relevance = "INCIDENTAL"
                conf = max(0.50, conf - 0.10)

            company_matches.append(
                CompanyMatch(
                    ticker=str(info["ticker"]),
                    company_name=str(info["company_name"]),
                    sector=str(info["sector"]),
                    relevance=relevance,
                    confidence=round(conf, 4),
                    match_type=str(info["match_type"]),
                    matched_text=str(info["matched_text"]),
                    evidence_span=str(info["evidence_span"]),
                    in_headline=in_hl,
                    mention_count=mc,
                )
            )

        # Sort PRIMARY first, then by confidence & mention_count
        tier_order = {"PRIMARY": 0, "SECONDARY": 1, "INCIDENTAL": 2}
        company_matches.sort(key=lambda c: (tier_order[c.relevance], -c.confidence, -c.mention_count, c.ticker))

        # 6. Sector detection (from matched companies + sector-wide regexes)
        sectors: List[str] = []
        for cm in company_matches:
            if cm.sector and cm.sector != "Unknown" and cm.sector not in sectors:
                sectors.append(cm.sector)
        for sec_name, pat in SECTOR_PATTERNS.items():
            if pat.search(full_text) and sec_name not in sectors:
                sectors.append(sec_name)

        # 7. Overall scope classification
        if any(c.relevance in ("PRIMARY", "SECONDARY") for c in company_matches):
            scope = "COMPANY_SPECIFIC"
        elif sectors and any(s != "Gold & Forex / Macro" for s in sectors):
            scope = "SECTOR_WIDE"
        elif MARKET_WIDE_RE.search(full_text) or "Gold & Forex / Macro" in sectors:
            scope = "MARKET_WIDE"
        else:
            scope = "OTHER"

        return EntityLinkResult(companies=company_matches, sectors=sectors, scope=scope)
