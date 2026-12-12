# SIMMRA Civil-Resilience Environment (`simmra_puffer_env`)

A standalone Rust + Python vectorized RL environment modeling coupled flood-surge response, 48V microgrid dispatch, hospital backup reserve margins, and transit bridge availability for coupled civil-infrastructure policy experimentation.

## Scope & Physical Model Disclosure
This repository is a **high-throughput RL sandbox and PPO infrastructure testbed** designed for fast multi-agent / RL policy experimentation, not a spatially distributed hydraulic engineering solver:
- **Hydrology (`c_step`):** Lumped 1D mass-continuity scalar water-level surrogate (`dh/dt = (Q_in - Q_manning - Q_barrier) / A`, `dt = 300s`, basin area `A = 2.4e6 m^2`, Manning `n = 0.032`, `S0 = 0.0004`), rather than a 1D/2D spatial Saint-Venant PDE solver.
- **Coupled Subsystems:** 48V microgrid battery state-of-charge (`2400 Wh` capacity), thresholded Ottawa bridge availability (`4.85m..5.60m`), and hospital `240 min` backup autonomy countdown.
- **Execution & Parallelism:** Inner `c_step` physics loop runs zero-heap-allocation in the single-core inline loop over contiguous C-ABI buffers (single-core auto-vectorization hints via `-C target-cpu=native` below `32,768` envs; multi-core `std::thread::scope` at `>= 32,768` envs). Rust `c_train_ppo` parallelizes gradient accumulation via `std::thread::scope`.

## Acknowledgements
- **PufferLib (`@jsuarez` / Joseph Suarez & Costa Huang):** Modeled on PufferLib's flat-buffer Ocean C-ABI design (`c_reset` / `c_step` over contiguous observations, actions, rewards, and terminals arrays).
- **Open Civic Data:** Thresholds inspired by ECCC hydrometric gauges (`02KF005` / `02LA004`) and Ottawa bridge elevation cutoffs.

## Quickstart & Verified CPU Benchmarks
```bash
python run_bench.py
python multi_seed_bench.py
```

Measured on CPU (`rustc -O -C target-cpu=native`, zero GPU/CUDA, zero external ML frameworks):
- **Vectorized Physics Step:** `55.51M` steps/sec (`4,096` inline) | `35.83M` steps/sec (`32,768` multi-core) | `92.44M` steps/sec (`65,536` multi-core)
- **Native Rust 4-Epoch PPO (`422` params, `3.15M` steps):** `1.47M` steps/sec (`2135.4 ms`, `ep_return=64.6099`)
- **Pure NumPy + Rust C-ABI PPO (`ppo_train.py`, `3.15M` steps):** `485,057` steps/sec (using pre-reset `terminal_observation` shaping) (uses domain-structured weight initialization and CIB-coupled reward shaping during training; evaluated on unshaped environment reward).

## True 10-Seed Evaluation (`seeds 99990..99999`, `104.86M` PPO eval steps (`10x10` crossed))
`multi_seed_bench.py` trains `10` independent policies (`train_seeds 2026..2035`) and evaluates each over `256` steps x `4,096` envs on unseen `eval_seeds 99990..99999` (plus exact 2D slab segment-AABB collision regression check):

| Policy | Median (P50) | IQR (P75-P25) | CVaR Worst-20% | Mean +- Std |
| :--- | :---: | :---: | :---: | :---: |
| **Hold (No-Op)** | `0.8972` | `0.0002` | `0.8971` | `0.8973 +- 0.0002` |
| **Random Policy** | `0.8945` | `0.0001` | `0.8944` | `0.8945 +- 0.0001` |
| **Rule Heuristic** | `0.8984` | `0.0000` | `0.8983` | `0.8984 +- 0.0000` |
| **Threshold (>4.75m)** | `0.9170` | `0.0000` | `0.9170` | `0.9170 +- 0.0000` |
| **Tuned Rule (time+SoC)** | `0.9408` | `0.0000` | `0.9408` | `0.9408 +- 0.0000` |
| **Untrained Prior** | `0.8708` | `0.0213` | `0.8592` | `0.8762 +- 0.0159` |
| **Trained PPO (422p)** | `0.9270` | `0.0039` | `0.9247` | `0.9272 +- 0.0021` |
| **Delta (PPO - Tuned)** | `-0.0139` | `0.0038` | `-0.0161` | `-0.0137 +- 0.0021` |

## Native Geometry & Spatial Utilities (`simmra_puffer.rs`)
- `c_filter_nav_segments`: Exact 2D slab method line-segment vs. AABB intersection filter (verified against through-box segments whose endpoints and midpoint lie outside the obstacle box).
- `c_emit_multi_prism_stl`: Watertight binary STL procedural mesh exporter (`12` triangles / `600` bytes per prism).

