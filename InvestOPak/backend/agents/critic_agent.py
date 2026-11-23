"""InvestOPak FYP-2 — Agent 3: Evidence-Based Disconfirmation & Critic Agent
=============================================================================
Evaluates trading hypotheses against counter-evidence:
  1. Technical divergence (Price vs EMA vs MACD, OBV divergence, RSI exhaustion)
  2. Volatility and liquidity anomalies (ATR expansion, volume dry-up)
  3. Fundamental financial headwinds (debt/equity leverage, negative earnings)
  4. News sentiment contradictions (negative news vs bullish signal)
  5. Formulates explicit Bear-Case vs Bull-Case dialectic synthesis.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
import pandas as pd
from .. import conflicts


class DisconfirmationCriticAgent:
    """Agent 3: Evaluates counterarguments, technical conflicts, and fundamental risks."""

    def __init__(self, name: str = "DisconfirmationCriticAgent"):
        self.name = name

    def evaluate(
        self,
        ticker: str,
        hypothesis: str,
        df: pd.DataFrame,
        indicators: Dict[str, Any],
        regime_info: Dict[str, Any],
        fundamental_profile: Optional[Dict[str, Any]] = None,
        news_citations: Optional[List[Dict[str, Any]]] = None,
        market_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run deep disconfirmation analysis and build dialectic counterarguments."""
        ticker = ticker.upper()
        conflicts_list: List[Dict[str, str]] = []

        # 1. Base quantitative rule conflicts
        base_conflicts = conflicts.detect_conflicts(
            df=df,
            ind=indicators,
            regime_info=regime_info,
            market_info=market_info
        )
        conflicts_list.extend(base_conflicts)

        # 2. PSX Liquidity & Volatility Stress
        if df is not None and len(df) >= 20:
            if "volume" in df.columns:
                rec_vol = float(df["volume"].iloc[-5:].mean())
                base_vol = float(df["volume"].iloc[-60:].mean()) if len(df) >= 60 else rec_vol
                if base_vol > 0 and rec_vol < 0.35 * base_vol:
                    conflicts_list.append({
                        "rule": "liquidity_dry_up",
                        "severity": "warning",
                        "text": f"Recent 5-day volume ({rec_vol:,.0f}) is 65% below 60-day baseline ({base_vol:,.0f}), indicating liquidity trap risk."
                    })
            if "high" in df.columns and "low" in df.columns:
                tr = float((df["high"] - df["low"]).iloc[-5:].mean())
                b_tr = float((df["high"] - df["low"]).iloc[-60:].mean()) if len(df) >= 60 else tr
                if b_tr > 0 and tr > 2.2 * b_tr:
                    conflicts_list.append({
                        "rule": "volatility_spike",
                        "severity": "caution",
                        "text": f"True range ({tr:.2f}) expanded 2.2x over baseline ({b_tr:.2f}), elevating whipsaw and gap-risk."
                    })

        # 3. Fundamental Headwind Checks
        if fundamental_profile:
            de = fundamental_profile.get("debt_to_equity", 0.0)
            pe = fundamental_profile.get("pe_ratio", 0.0)
            eg = fundamental_profile.get("earnings_growth_yoy", 0.0)
            if de and de > 2.5:
                conflicts_list.append({
                    "rule": "high_leverage_headwind",
                    "severity": "warning",
                    "text": f"Debt-to-Equity ratio ({de:.2f}) exceeds 2.5x threshold; elevated sensitivity to high KIBOR/interest rates."
                })
            if pe and pe > 30.0:
                conflicts_list.append({
                    "rule": "stretched_valuation",
                    "severity": "caution",
                    "text": f"Price-to-Earnings ratio ({pe:.1f}x) is significantly elevated above PSX historical median (~7-10x)."
                })
            if eg and eg < -0.15:
                conflicts_list.append({
                    "rule": "contracting_earnings",
                    "severity": "warning",
                    "text": f"Year-over-Year earnings contracted by {abs(eg)*100:.1f}%, indicating operational margin pressure."
                })

        # 4. News Sentiment Contradiction
        if news_citations:
            neg_news = [n for n in news_citations if n.get("sentiment_label") == "Negative" or n.get("sentiment_score", 0.0) < -0.2]
            if hypothesis.upper() in ["BULLISH", "UP"] and len(neg_news) >= 2:
                headlines = "; ".join([f"'{n['headline'][:60]}'" for n in neg_news[:2]])
                conflicts_list.append({
                    "rule": "sentiment_hypothesis_divergence",
                    "severity": "warning",
                    "text": f"Bullish hypothesis contradicts recent negative news coverage: {headlines}."
                })

        # 5. Formulate Dialectic Counterarguments
        warnings = [c for c in conflicts_list if c.get("severity") == "warning"]
        cautions = [c for c in conflicts_list if c.get("severity") == "caution"]

        if len(warnings) >= 2 or (hypothesis.upper() in ["BULLISH", "UP"] and any("overbought" in w.get("rule", "") or "divergence" in w.get("rule", "") for w in warnings)):
            verdict = "REJECT"
            critic_score = 0.35
            bear_thesis = (
                f"Bear Case Dominates: Multiple severe contradictions identified ({len(warnings)} warnings). "
                f"Technical divergence and fundamental/news headwinds suggest high probability of false breakout or distribution."
            )
            bull_counter = "Bull case relies on backward momentum that lacks institutional volume or fundamental confirmation."
        elif len(warnings) == 1 or len(cautions) >= 2:
            verdict = "CAUTION"
            critic_score = 0.65
            bear_thesis = (
                f"Cautious Outlook: {len(warnings)} warning and {len(cautions)} cautions present. "
                f"Upside exists but is constrained by liquidity dry-up or momentum deceleration."
            )
            bull_counter = "Favorable technical trend remains intact but position size should be halved with tight risk stops."
        else:
            verdict = "APPROVE"
            critic_score = 0.95
            bear_thesis = "Bear Case Subdued: No critical structural contradictions detected between indicators, regime, and news."
            bull_counter = f"Hypothesis ({hypothesis}) is coherent with market regime and supported by volume and trend structure."

        return {
            "agent": self.name,
            "ticker": ticker,
            "hypothesis": hypothesis,
            "verdict": verdict,
            "critic_score": critic_score,
            "bear_case_thesis": bear_thesis,
            "bull_case_counterargument": bull_counter,
            "conflicts_detected": conflicts_list,
            "warning_count": len(warnings),
            "caution_count": len(cautions),
        }


critic_agent = DisconfirmationCriticAgent()
