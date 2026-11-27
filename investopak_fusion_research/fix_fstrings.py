with open('investopak_fusion_research/run_final_fyp2_reconciliation.py', 'r', encoding='utf-8') as f:
    text = f.read()

funcs = [
    'write_dataset_reconciliation',
    'write_leakage_and_pit_audit',
    'write_alphagen_and_ga_ablations',
    'write_statistical_validity_report',
    'write_finbert_sentiment_evaluation',
    'write_backtest_execution_reconciliation',
    'write_final_model_selection',
    'write_multi_agent_architecture',
    'write_rag_and_critic_evaluation',
    'write_api_and_frontend_integration',
    'write_shadow_evaluation_protocol',
    'write_fyp2_research_contributions',
    'write_remaining_blockers_and_next_actions',
]

for fn in funcs:
    target = f"def {fn}():\n    content = f\"\"\""
    repl = f"def {fn}():\n    content = \"\"\""
    if target in text:
        text = text.replace(target, repl)
        print(f"Fixed {fn}")
    else:
        print(f"Target not found for {fn}")

# Also replace {datetime.now().strftime('%Y-%m-%d %H:%M:%S PKT')} if it was left in non-f-strings
# We can do that or leave it as static 2026-11-23 timestamp
import datetime
ts = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S PKT')
text = text.replace("{datetime.now().strftime('%Y-%m-%d %H:%M:%S PKT')}", ts)

with open('investopak_fusion_research/run_final_fyp2_reconciliation.py', 'w', encoding='utf-8') as f:
    f.write(text)

print("All functions updated successfully.")
