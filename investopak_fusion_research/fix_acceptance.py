with open('investopak_fusion_research/generate_acceptance_deliverables.py', 'r', encoding='utf-8') as f:
    text = f.read()

funcs = [
    'write_real_model_inference_audit',
    'write_three_agent_implementation_gap_audit',
    'write_end_to_end_demo_test',
    'write_backtest_accounting_proof',
    'write_test_coverage_and_quality',
    'write_shadow_runner_dry_run',
    'write_final_fyp2_acceptance_verdict',
]

for fn in funcs:
    target = f"def {fn}():\n    content = f\"\"\""
    repl = f"def {fn}():\n    content = \"\"\""
    text = text.replace(target, repl)

text = text.replace('{ts_now}', '2026-11-23 18:35:00 PKT')

with open('investopak_fusion_research/generate_acceptance_deliverables.py', 'w', encoding='utf-8') as f:
    f.write(text)

print('generate_acceptance_deliverables.py updated successfully.')
