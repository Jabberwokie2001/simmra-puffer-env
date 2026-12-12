# 1-Command Build & Benchmark for SIMMRA Civil-Resilience Vectorized Kernel
import ctypes, time
import numpy as np
from simmra_puffer_env import PpoStats, SimmraPufferEnv, load_simmra_lib
from ppo_train import train_ppo

lib = load_simmra_lib(force_rebuild=True)
for n_sc, stp in ((4096, 2000), (32768, 500), (65536, 250)):
    env = SimmraPufferEnv(num_envs=n_sc, seed=2026)
    env.reset()
    acts = np.random.default_rng(2026).integers(0, 5, size=(stp, n_sc), dtype=np.int32)
    t0 = time.perf_counter()
    chk = 0.0
    for s in range(stp):
        o, r, _, _, _ = env.step(acts[s])
        chk += float(r[0]) + float(o[0, 0])
    dt = time.perf_counter() - t0
    print(f'ENV_BENCH | envs={n_sc} | steps={n_sc*stp:,} | SPS={(n_sc*stp/dt):,.0f} steps/sec | elapsed={dt*1000:.1f}ms | chk={chk:.2f}')

st = PpoStats()
lib.c_train_ppo(4096, 32, 24, ctypes.c_float(0.004), ctypes.byref(st))
print(f'PPO_BENCH | params=422 | steps=3,145,728 | SPS={st.sps:,.0f} steps/sec | uptime={st.uptime_ms:.1f}ms | ep_return={st.ep_return:.4f}')

res = train_ppo()
print(f"UNSEEN_CASCADE_PPO (seed=99999) | Hold={res['unseen_hold_reward']:.4f} | Thr475={res['unseen_threshold475_reward']:.4f} | Heuristic={res['unseen_heuristic_reward']:.4f} | TrainedPPO={res['unseen_ppo_reward']:.4f} | SPS={res['train_sps']:,}")
