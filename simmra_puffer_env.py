# CE-751P | PufferLib Ocean-Compatible Python Wrapper for SIMMRA Civil-Resilience Kernel
import ctypes, time
from pathlib import Path
import numpy as np

class _CSimmraVec(ctypes.Structure):
    _fields_ = [
        ("n_envs", ctypes.c_size_t),
        ("seed", ctypes.c_uint64),
        ("obs", ctypes.POINTER(ctypes.c_float)),
        ("actions", ctypes.POINTER(ctypes.c_int32)),
        ("rewards", ctypes.POINTER(ctypes.c_float)),
        ("terminals", ctypes.POINTER(ctypes.c_uint8)),
    ]

class SimmraPufferEnv:
    def __init__(self, num_envs: int = 4096, seed: int = 2026):
        self.num_envs = num_envs
        self.observations = np.zeros((num_envs, 6), dtype=np.float32)
        self.actions = np.zeros((num_envs,), dtype=np.int32)
        self.rewards = np.zeros((num_envs,), dtype=np.float32)
        self.terminals = np.zeros((num_envs,), dtype=np.uint8)
        self.truncations = np.zeros((num_envs,), dtype=np.uint8)
        dll = Path(__file__).resolve().parent / "simmra_puffer_env.dll"
        self.lib = ctypes.CDLL(str(dll))
        self.c_vec = _CSimmraVec(
            num_envs, seed,
            self.observations.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.actions.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.rewards.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.terminals.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )

    def reset(self):
        self.lib.c_reset(ctypes.byref(self.c_vec))
        return self.observations, [{} for _ in range(min(4, self.num_envs))]

    def step(self, actions: np.ndarray | None = None):
        if actions is not None:
            np.copyto(self.actions, actions)
        self.lib.c_step(ctypes.byref(self.c_vec))
        return self.observations, self.rewards, self.terminals, self.truncations, []

if __name__ == "__main__":
    n_envs, n_steps = 4096, 2000
    env = SimmraPufferEnv(num_envs=n_envs, seed=2026)
    obs, _ = env.reset()
    rng = np.random.default_rng(2026)
    act_buf = rng.integers(0, 5, size=(n_steps, n_envs), dtype=np.int32)
    t0 = time.perf_counter()
    for s in range(n_steps):
        env.step(act_buf[s])
    dt = time.perf_counter() - t0
    sps = (n_envs * n_steps) / dt
    print(f"SIMMRA_PUFFER_BENCH | envs={n_envs} | steps={n_steps} | total={n_envs*n_steps:,d} | elapsed_s={dt:.4f} | SPS={sps:,.0f} steps/sec | mean_rew={float(env.rewards.mean()):.4f}")
