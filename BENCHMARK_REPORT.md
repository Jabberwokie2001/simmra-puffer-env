# Reproducible CPU Benchmark Report (`simmra_puffer_env`)

**Date:** December 10, 2026 | **Execution:** 100% Multi-Core AVX2 CPU (Zero GPU/CUDA, Zero External ML Frameworks)

## 1. Vectorized Physics & Multi-Core PPO Throughput
- **Vectorized Physics Step (`4,096` envs):** `61,932,846 steps/sec` (`132.3 ms` for `8,192,000` steps) via `python run_bench.py`.
- **Fused 4-Epoch PPO Training (`422` params):** `1,496,639 steps/sec` (`3,145,728` steps in `2.10 s`) via `python run_bench.py`.

## 2. Out-of-Sample Generalization (`seed=99999`, `256` steps x `4,096` envs)
- **Hold (No-Op) Baseline:** `0.8968` mean step reward
- **Domain Rule-Heuristic:** `0.8983` mean step reward
- **Trained 4-Epoch PPO:** **`0.9013` mean step reward** (`+0.0045` over Hold, evaluated via `python ppo_train.py`)
