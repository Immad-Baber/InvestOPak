# InvestOPak — Production Model Promotion Plan (Approval Gate)

**Current Production Checkpoints (Preserved Untouched):**
- `candidate_5d_tn.joblib` (`04874453...`)
- `candidate_10d_tnh.joblib` (`bdceaa87...`)
- `candidate_20d_tfn.joblib` (`613cae15...`)

**Separately Versioned Purged Candidates (`investopak_fusion_research/models/purged_v2/`):**
- `candidate_5d_tn_purged_v2.joblib` (`99450049...`) — **Recommended for Promotion**: eliminates 495-row leakage and cuts ECE from `0.0828` to `0.0075` (`Acc = 0.4181`, `LL = 1.0741`).
- `candidate_20d_tfn_purged_v2.joblib` (`b982fe18...`) — **Recommended for Promotion**: eliminates 1,973-row leakage and cuts ECE from `0.1712` to `0.0202` (`Acc = 0.5132`, `LL = 0.6949`).
- `candidate_10d_tnh_proxy_purged_v2.joblib` (`b8fe7c86...`) — **Hold / Do Not Promote**: `10D` with `max_iter=120` underperformed (`Acc = 0.3393`); recommend promoting a `Causal HMM Filtered Probs` (`Exp D`) 10D model after full hyperparameter tuning in FYP2.

**No production checkpoints were overwritten. Promotion awaits explicit user approval.**
