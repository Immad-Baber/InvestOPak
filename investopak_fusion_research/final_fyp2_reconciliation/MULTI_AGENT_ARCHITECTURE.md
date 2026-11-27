# InvestOPak FYP-2 — Multi-Agent AI Architecture Specification

**Audit Execution Timestamp:** 2026-11-23 18:09:55 PKT  
**Package:** `PSX-prototype-/InvestOPak/backend/agents/`  

---

## 1. Tri-Agent Collaborative System Architecture

```mermaid
graph TD
    User([Investor / API Client]) --> API[FastAPI /api/v2/multi-agent/analyze]
    API --> A1[Agent 1: Screener & Orchestrator]
    
    subgraph MultiAgentCore [Tri-Agent Quantitative Engine]
        A1 -->|Query Horizon Models| MReg[Candidate Model Registry]
        A1 -->|Request Historical Evidence| A2[Agent 2: Evidence RAG Agent]
        A1 -->|Submit Hypothesis| A3[Agent 3: Disconfirmation Critic Agent]
        
        MReg -->|5d, 10d, 20d Predictions| A1
        A2 -->|Analog Setups & Win Rate| A1
        A3 -->|Rule Contradictions & Risk Verdict| A1
    end
    
    A1 --> Synth[Decision Synthesis Engine]
    Synth -->|Synthesized Action & Confidence| Response[Structured Response & PDF Report]
```

---

## 2. Agent Roles and Specifications

### Agent 1: Screener & Orchestrator (`orchestrator.py`)
- Coordinates market screening and multi-horizon model predictions.
- Dispatches parallel queries to Agent 2 (RAG) and Agent 3 (Critic).
- Computes synthesized confidence score: $Score = (0.40 \cdot P_{ML} + 0.35 \cdot WR_{RAG}) \cdot CriticScore$.
- Outputs final action verdict (`STRONG_BUY`, `ACCUMULATE`, `HOLD`, `REDUCE`, `AVOID`).

### Agent 2: Evidence & Similar Cases RAG (`rag_agent.py`)
- Searches historical PSX price, momentum, and regime vectors for analog market setups.
- Calculates empirical forward return distributions and win rates over the target horizon.
- Grounded in verified historical outcomes rather than unconstrained generative reasoning.

### Agent 3: Disconfirmation & Critic Agent (`critic_agent.py`)
- Enforces institutional risk rules:
  1. Price vs EMA vs MACD momentum divergence.
  2. RSI overbought in Bullish regimes / oversold in Bearish regimes.
  3. On-Balance Volume (OBV) divergence (smart money distribution).
  4. ATR volatility expansion and volume liquidity dry-up.
- Issues disconfirmation verdict (`APPROVE`, `CAUTION`, `REJECT`).
