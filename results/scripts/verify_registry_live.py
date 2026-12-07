import sys
sys.path.insert(0, r"c:\Users\FastComputer\Downloads\psx prototype\PSX-prototype-\InvestOPak")
from backend.model_registry import CANDIDATE_MODEL_REGISTRY, _get_candidate_bundle, get_real_candidate_prediction

for h in (5, 10, 20):
    b = _get_candidate_bundle(h)
    r = get_real_candidate_prediction("OGDC", horizon_days=h)
    print(f"H={h}D | file={CANDIDATE_MODEL_REGISTRY[f'{h}d']['artifact_file']} | feats={len(b['feature_cols'])} | pred={r.predicted_class} ({r.confidence:.4f}) | date={r.session_date}")
