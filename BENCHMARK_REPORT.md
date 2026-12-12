# SIMMRA Civil-Resilience Environment (`simmra_puffer_env`) ? Verified Benchmark Report

- **Date:** 2026-12-12
- **Build Command:** `rustc -O -C target-cpu=native --crate-type=cdylib simmra_puffer.rs -o simmra_puffer_env.dll`
- **Hardware / Execution:** 100% CPU (zero GPU/CUDA, zero external ML frameworks)
- **Model Scope:** Lumped 1D continuity-discharge scalar water-level surrogate (`dt=300s`, `A=2.4e6 m^2`, Manning `n=0.032`, `S0=0.0004`) coupled with 48V microgrid SoC (`2400 Wh`), thresholded Ottawa bridge availability (`4.85m..5.60m`), and hospital `240 min` backup countdown.

## 1. Throughput Benchmarks (`run_bench.py`)
- **Vectorized Physics Step (`4,096` envs, `8,192,000` steps):** `22,745,617` steps/sec (`360.2 ms`, checksum `chk=10596.93`)
- **Native Rust 4-Epoch PPO (`422` params, `3,145,728` steps):** `1,370,430` steps/sec (`2295.4 ms`, `ep_return=63.3800`)
- **Pure NumPy + Rust C-ABI PPO (`ppo_train.py`, `3,145,728` steps):** `507,149` steps/sec (uses domain-structured weight initialization and CIB-coupled reward shaping during training; evaluated on unshaped environment reward)

## 2. True 10-Seed Generalization & Geometry Regression (`multi_seed_bench.py`)
- **Geometry Regression (`c_filter_nav_segments`):** `SLAB_AABB_REGRESSION: PASS` (2D slab intersection verified against through-box segment `(-10,0)->(10,0)` crossing `[2,-1,4,1]` with exterior endpoints and midpoint).
- **Protocol:** `10` independent training seeds (`2026..2035`) evaluated across `10` unseen seeds (`99990..99999`), `256` steps x `4,096` envs per seed (`10,485,760` total evaluation steps).

| Policy | Median (P50) | IQR (P75-P25) | CVaR Worst-20% | Mean +- Std |
| :--- | :---: | :---: | :---: | :---: |
| **Hold (No-Op)** | `0.8971` | `0.0004` | `0.8968` | `0.8971 +- 0.0002` |
| **Random Policy** | `0.8944` | `0.0001` | `0.8943` | `0.8944 +- 0.0001` |
| **Rule Heuristic** | `0.8984` | `0.0000` | `0.8982` | `0.8984 +- 0.0001` |
| **Trained PPO (422 params)** | **`0.9042`** | `0.0057` | `0.8976` | **`0.9047 +- 0.0051`** |
