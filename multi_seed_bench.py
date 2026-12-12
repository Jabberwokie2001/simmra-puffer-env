import ctypes, json, numpy as np
from pathlib import Path
from simmra_puffer_env import SimmraPufferEnv
from ppo_train import train_ppo

def _eval_random(seed: int, num_envs: int = 4096, steps: int = 256) -> float:
    te = SimmraPufferEnv(num_envs=num_envs, seed=seed)
    te.reset()
    rng = np.random.default_rng(seed + 1000)
    r_sum = 0.0
    for _ in range(steps):
        _, rw, _, _, _ = te.step(rng.integers(0, 5, size=num_envs, dtype=np.int32))
        r_sum += float(rw.mean())
    return round(r_sum / steps, 4)

def verify_slab_aabb() -> bool:
    here = Path(__file__).resolve().parent
    lib = ctypes.CDLL(str(here / "simmra_puffer_env.dll"))
    segs = np.array([-10.0, 0.0, 10.0, 0.0, -10.0, 5.0, 10.0, 5.0], dtype=np.float32)
    aabbs = np.array([2.0, -1.0, 4.0, 1.0], dtype=np.float32)
    out = np.zeros(2, dtype=np.uint8)
    kept = lib.c_filter_nav_segments(
        segs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 2,
        aabbs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
    )
    assert kept == 1 and out[0] == 0 and out[1] == 1, f"Slab AABB failed: kept={kept}, out={out}"
    return True

def _ce086_stats(vals: list[float]) -> dict:
    arr = np.sort(np.asarray(vals, dtype=np.float64))
    p25, p50, p75 = np.percentile(arr, [25, 50, 75])
    k20 = max(1, int(np.ceil(0.20 * len(arr))))
    return {
        "p50": round(float(p50), 4),
        "iqr": round(float(p75 - p25), 4),
        "cvar_worst20": round(float(arr[:k20].mean()), 4),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
    }

def run_10_seed_eval() -> dict:
    rows = {k: [] for k in ("Hold", "Random", "RuleHeuristic", "TrainedPPO")}
    for idx, eval_seed in enumerate(range(99990, 100000)):
        res = train_ppo(train_seed=2026 + idx, eval_seed=eval_seed, save_json=(eval_seed == 99999))
        rows["Hold"].append(res["unseen_hold_reward"])
        rows["Random"].append(_eval_random(eval_seed))
        rows["RuleHeuristic"].append(res["unseen_heuristic_reward"])
        rows["TrainedPPO"].append(res["unseen_ppo_reward"])
    stats = {k: _ce086_stats(v) for k, v in rows.items()}
    print("SLAB_AABB_REGRESSION: PASS")
    print("TRUE_10_SEED_EVAL (train_seeds 2026..2035, eval_seeds 99990..99999, 10.48M eval steps):")
    for k, s in stats.items():
        print(f"  {k:13s} | P50={s['p50']:.4f} | IQR={s['iqr']:.4f} | CVaR20={s['cvar_worst20']:.4f} | mean={s['mean']:.4f}+-{s['std']:.4f}")
    return stats

if __name__ == "__main__":
    verify_slab_aabb()
    run_10_seed_eval()
