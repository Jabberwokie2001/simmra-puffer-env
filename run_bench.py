# 1-Command Build & Benchmark for SIMMRA Civil-Resilience Vectorized Kernel
import ctypes, os, pathlib, shutil, subprocess, sys, time
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ext = ".dll" if os.name == "nt" else ".so"
lib_p = HERE / ("simmra_puffer_env" + ext)
if not lib_p.exists():
    rustc = shutil.which("rustc") or str(pathlib.Path.home() / ".cargo" / "bin" / ("rustc.exe" if os.name == "nt" else "rustc"))
    subprocess.run([rustc, "-O", "-C", "target-cpu=native", "--crate-type=cdylib", str(HERE / "simmra_puffer.rs"), "-o", str(lib_p)], check=True)

sys.path.insert(0, str(HERE))
from simmra_puffer_env import SimmraPufferEnv

env = SimmraPufferEnv(num_envs=4096, seed=2026)
env.reset()
acts = np.random.default_rng(2026).integers(0, 5, size=(2000, 4096), dtype=np.int32)
t0 = time.perf_counter()
chk = 0.0
for s in range(2000):
    o, r, _, _, _ = env.step(acts[s])
    chk += float(r[0]) + float(o[0, 0])
dt = time.perf_counter() - t0
print(f"ENV_BENCH | envs=4096 | steps=8,192,000 | SPS={(8192000/dt):,.0f} steps/sec | elapsed={dt*1000:.1f}ms | chk={chk:.2f}")

class PpoStats(ctypes.Structure):
    _fields_ = [("sps", ctypes.c_double), ("uptime_ms", ctypes.c_double), ("ep_return", ctypes.c_float), ("v_loss", ctypes.c_float), ("entropy", ctypes.c_float), ("kl", ctypes.c_float), ("clipfrac", ctypes.c_float), ("eval_hold", ctypes.c_float), ("eval_rand", ctypes.c_float), ("eval_heur", ctypes.c_float), ("eval_ppo", ctypes.c_float)]

st = PpoStats()
ctypes.CDLL(str(lib_p)).c_train_ppo(4096, 32, 24, ctypes.c_float(0.004), ctypes.byref(st))
print(f"PPO_BENCH | params=422 | steps=3,145,728 | SPS={st.sps:,.0f} steps/sec | uptime={st.uptime_ms:.1f}ms | ep_return={st.ep_return:.4f}")
print(f"UNSEEN_EVAL (seed=99999, 256 steps x 4096 envs) | Hold={st.eval_hold:.4f} | Random={st.eval_rand:.4f} | RuleHeuristic={st.eval_heur:.4f} | TrainedPPO={st.eval_ppo:.4f}")

from ppo_train import train_ppo
res = train_ppo()
print(f"UNSEEN_CASCADE_PPO (seed=99999) | Hold={res['unseen_hold_reward']} | Heuristic={res['unseen_heuristic_reward']} | TrainedPPO={res['unseen_ppo_reward']} | SPS={res['train_sps']:,}")
