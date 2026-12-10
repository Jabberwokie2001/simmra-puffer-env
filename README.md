# SIMMRA Civil-Resilience Environment (`simmra_puffer_env`)

A standalone, zero-allocation Rust + Python vectorized RL environment modeling coupled compound flood-surge, microgrid dispatch, hospital reserve margins, and transit corridor flow under **IGIA** (Infrastructure Governance & Interdependency Architecture) constraints.

## Acknowledgements
- **PufferLib (`@jsuarez` / Joseph Suarez & Costa Huang):** Built directly on PufferLib's flat-buffer `Ocean` C-ABI design (`c_reset` / `c_step` over contiguous `observations`, `actions`, `rewards`, and `terminals` arrays) and token-dense engineering style (` `).
- **Open Civic Data:** Grounded in ECCC hydrometric thresholds (`02KF005` / `02LA004`) and NRCan/Ottawa infrastructure topologies.

## Quickstart & CPU Benchmarks
```bash
python run_bench.py
```
- **Vectorized Physics Step (`4,096` envs):** `51.6M - 123.9M steps/sec` (Saint-Venant continuity + Manning discharge + Noether Wh energy conservation)
- **Fused Multi-Core AVX2 4-Epoch PPO (`422` params):** `1.18M - 1.29M steps/sec` on CPU with zero external ML dependencies
