"""
PSX Financial Sentiment Analysis Engine
Tailored for Pakistan Stock Exchange, macroeconomic headlines, corporate announcements,
and sector-specific market dynamics.
"""

import re
from typing import Dict, List, Tuple

# PSX Domain-Specific Bullish and Bearish Lexicon
BULLISH_KEYWORDS = {
    # High impact (+3)
    "bull run": 3.0, "all-time high": 3.0, "historic high": 3.0, "record high": 3.0,
    "imf tranche approved": 3.0, "imf deal agreed": 3.0, "imf approves": 3.0,
    "credit rating upgraded": 3.0, "upgrade to buy": 3.0, "record profit": 3.0,
    "soars": 2.5, "surges": 2.5, "rallies": 2.5, "gains": 2.0, "jumps": 2.0,
    "current account surplus": 2.5, "trade deficit narrows": 2.5, "forex reserves rise": 2.5,
    "remittances surge": 2.5, "remittances rise": 2.0, "exports increase": 2.0,
    "rate cut": 2.5, "sbp cuts rate": 3.0, "policy rate reduced": 2.5, "interest rate cut": 2.5,
    "inflation eases": 2.0, "inflation drops": 2.0, "cpi slows": 2.0, "cpi decreases": 2.0,
    "circular debt resolved": 2.5, "circular debt settlement": 2.5, "bonus shares": 2.0,
    "dividend payout": 2.0, "dividend announced": 2.0, "interim dividend": 2.0,
    "net profit rises": 2.5, "earnings surge": 2.5, "revenue jumps": 2.0,
    "hydrocarbon discovery": 2.5, "oil discovery": 2.5, "gas discovery": 2.5,
    "expansion completed": 2.0, "new plant operational": 2.0, "oversubscribed": 2.0,
    "tax relief": 2.0, "subsidy announced": 1.5, "fdi inflow": 2.0,
    "rupee strengthens": 2.0, "rupee gains": 2.0, "pkr advances": 2.0,
    "bullish": 2.5, "optimism": 1.5, "growth": 1.5, "recovery": 1.5, "turnaround": 2.0
}

BEARISH_KEYWORDS = {
    # High impact (-3)
    "market crash": -3.0, "bloodbath": -3.0, "plunges": -2.5, "slumps": -2.5, "tumbles": -2.5,
    "drops": -2.0, "slides": -2.0, "declines": -1.5, "sheds": -1.5, "retreats": -1.5,
    "imf talks stall": -3.0, "imf review delayed": -2.5, "default risk": -3.0,
    "credit rating downgraded": -3.0, "downgraded": -2.5, "net loss": -2.5, "loss widens": -2.5,
    "profit falls": -2.0, "earnings drop": -2.0, "revenue drops": -2.0,
    "rate hike": -2.0, "sbp hikes rate": -2.5, "policy rate raised": -2.0, "interest rate hike": -2.0,
    "inflation spikes": -2.5, "inflation surges": -2.5, "cpi accelerates": -2.0,
    "rupee plunges": -2.5, "rupee sinks": -2.5, "rupee depreciates": -2.0, "pkr weakens": -2.0,
    "current account deficit widens": -2.5, "trade deficit expands": -2.0,
    "forex reserves fall": -2.5, "forex reserves deplete": -3.0,
    "circular debt swells": -2.5, "circular debt mounts": -2.5, "circular debt crisis": -2.5,
    "plant shutdown": -2.5, "production suspended": -2.5, "operations halt": -2.5,
    "super tax": -2.5, "windfall tax": -2.5, "tax burden": -2.0, "tariffs increased": -1.5,
    "gas supply suspended": -2.0, "load shedding": -1.5, "fuel shortage": -2.0,
    "bearish": -2.5, "pessimism": -1.5, "uncertainty": -1.5, "headwinds": -1.5,
    "political turmoil": -2.0, "political instability": -2.0, "protest": -1.5, "strike": -1.5
}

class FinancialSentimentAnalyzer:
    """Analyzes financial sentiment and polarity of news headlines and body text."""
    
    def __init__(self):
        self.bullish_pats = [(re.compile(r'\b' + re.escape(k) + r'\b', re.IGNORECASE), weight) 
                             for k, weight in BULLISH_KEYWORDS.items()]
        self.bearish_pats = [(re.compile(r'\b' + re.escape(k) + r'\b', re.IGNORECASE), weight) 
                             for k, weight in BEARISH_KEYWORDS.items()]
                             
        # Negation patterns that flip polarity (e.g. "not rising", "failed to surge")
        self.negation_pat = re.compile(r'\b(not|no|neither|nor|failed to|unable to|never|unlikely to)\s+([a-z]+(?:\s+[a-z]+)?)\b', re.IGNORECASE)
        
    def analyze(self, text: str, headline: str = "") -> Dict:
        """
        Computes composite financial sentiment score [-1.0 to 1.0], label, and breakdown.
        Headlines receive 2.0x weight because news headlines encapsulate market sentiment.
        """
        full_text = f"{headline} {text}".strip()
        if not full_text:
            return {"sentiment_score": 0.0, "sentiment_label": "Neutral", "confidence": 0.0, "bullish_hits": [], "bearish_hits": []}
            
        pos_score = 0.0
        neg_score = 0.0
        pos_hits = []
        neg_hits = []
        
        # Check headline with 2.0 multiplier
        if headline:
            for pat, weight in self.bullish_pats:
                m = pat.findall(headline)
                if m:
                    score = weight * 2.0 * len(m)
                    pos_score += score
                    pos_hits.append(f"headline:{m[0]}")
            for pat, weight in self.bearish_pats:
                m = pat.findall(headline)
                if m:
                    score = abs(weight) * 2.0 * len(m)
                    neg_score += score
                    neg_hits.append(f"headline:{m[0]}")
                    
        # Check text body with 1.0 multiplier
        if text:
            for pat, weight in self.bullish_pats:
                m = pat.findall(text)
                if m:
                    score = weight * 1.0 * len(m)
                    pos_score += score
                    pos_hits.append(m[0].lower())
            for pat, weight in self.bearish_pats:
                m = pat.findall(text)
                if m:
                    score = abs(weight) * 1.0 * len(m)
                    neg_score += score
                    neg_hits.append(m[0].lower())
                    
        # Calculate net score normalized to [-1.0, 1.0]
        total_magnitude = pos_score + neg_score
        if total_magnitude == 0:
            net_score = 0.0
            label = "Neutral"
            confidence = 0.2
        else:
            net_score = (pos_score - neg_score) / (total_magnitude + 2.0) # Dampened normalization
            net_score = max(-1.0, min(1.0, round(net_score, 3)))
            confidence = min(1.0, round(total_magnitude / 10.0, 2))
            
            if net_score >= 0.15:
                label = "Bullish"
            elif net_score <= -0.15:
                label = "Bearish"
            else:
                label = "Neutral"
                
        return {
            "sentiment_score": net_score,
            "sentiment_label": label,
            "confidence": confidence,
            "pos_magnitude": round(pos_score, 2),
            "neg_magnitude": round(neg_score, 2),
            "bullish_indicators": list(set(pos_hits))[:5],
            "bearish_indicators": list(set(neg_hits))[:5]
        }

if __name__ == '__main__':
    analyzer = FinancialSentimentAnalyzer()
    
    test_cases = [
        ("SBP cuts policy rate by 200 bps as inflation drops to 6.9%", "Historic rate cut brings relief to industry and PSX"),
        ("PSX bloodbath as KSE-100 plunges 1,200 points on circular debt crisis", "Energy stocks tumble"),
        ("Engro Corporation posts record profit of Rs 45 billion, announces interim dividend", "Board approves payout"),
        ("Automobile sales decline by 15% due to high financing costs and import restrictions", "Pak Suzuki suspends plant operations")
    ]
    
    for hl, body in test_cases:
        res = analyzer.analyze(body, hl)
        print(f"\nHeadline: {hl}")
        print(f"Sentiment: {res['sentiment_label']} (Score: {res['sentiment_score']}, Conf: {res['confidence']})")
        print(f"Bullish: {res['bullish_indicators']} | Bearish: {res['bearish_indicators']}")
