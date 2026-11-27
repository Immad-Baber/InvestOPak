import sys
from pathlib import Path
sys.path.insert(0, str(Path("PSX-prototype-/InvestOPak")))
from backend.model_registry import get_real_candidate_prediction, run_multi_agent_analysis, export_ticker_pdf_report

print("Testing Real Model Predictions & Multi-Agent Pipeline Across 3 Stocks...")

for sym in ["OGDC", "HBL", "SYS"]:
    p5 = get_real_candidate_prediction(sym, 5)
    p10 = get_real_candidate_prediction(sym, 10)
    p20 = get_real_candidate_prediction(sym, 20)
    print(f"\n[{sym}]")
    print(f"  5d:  Pred={p5.predicted_class}, Conf={p5.confidence:.3f}, Probs={p5.probabilities}")
    print(f"  10d: Pred={p10.predicted_class}, Conf={p10.confidence:.3f}, Probs={p10.probabilities}")
    print(f"  20d: Pred={p20.predicted_class}, Conf={p20.confidence:.3f}, Probs={p20.probabilities}")

    analysis = run_multi_agent_analysis(sym, 10)
    print(f"  Multi-Agent Action: {analysis['final_action']} (Confidence: {analysis['synthesized_confidence']})")
    print(f"  Tools Called: {analysis['tools_called_count']} in {analysis['execution_time_ms']} ms")
    cites = analysis["agent_evidence"]["agent_2_rag_citations"]
    print(f"  RAG News Citations: {len(cites)}")
    for c in cites[:2]:
        print(f"    - [{c['source']} | {c['published_at'][:10]}]: {c['headline'][:75]} (Sentiment: {c['sentiment_label']})")
    critic = analysis["agent_evidence"]["agent_3_critic_dialectic"]
    print(f"  Critic Verdict: {critic['verdict']} (Score: {critic['critic_score']})")
    print(f"  Bear-Case Thesis: {critic['bear_case_thesis'][:90]}...")

pdf = export_ticker_pdf_report("OGDC")
print(f"\nPDF generated successfully for OGDC: {len(pdf.body):,} bytes.")
