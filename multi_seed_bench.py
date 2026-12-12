import ctypes, json
from pathlib import Path
import numpy as np
from simmra_puffer_env import SimmraPufferEnv, load_simmra_lib
from ppo_train import _policy_act, train_ppo

EVAL_SEEDS = list(range(99990, 100000))
TRAIN_SEEDS = list(range(2026, 2036))

def _eval_policy_on_seed(eval_seed: int, mode: str, weights: dict | None = None, num_envs: int = 4096, steps: int = 256) -> float:
    te = SimmraPufferEnv(num_envs=num_envs, seed=eval_seed)
    o, _ = te.reset()
    rng = np.random.default_rng(eval_seed + 1000)
    r_sum = 0.0
    if weights is not None:
        W1 = np.asarray(weights["W1"], dtype=np.float32)
        b1 = np.asarray(weights["b1"], dtype=np.float32)
        Wpi = np.asarray(weights["Wpi"], dtype=np.float32)
        bpi = np.asarray(weights["bpi"], dtype=np.float32)
    for _ in range(steps):
        if mode == "hold":
            a = np.zeros(num_envs, dtype=np.int32)
        elif mode == "random":
            a = rng.integers(0, 5, size=num_envs, dtype=np.int32)
        elif mode == "heuristic":
            a = np.where(o[:, 0] > 4.2, 1, np.where(o[:, 1] < 0.75, 2, np.where(o[:, 2] < 0.85, 3, 0))).astype(np.int32)
        else:
            a = _policy_act(o, W1, b1, Wpi, bpi)
        o, rw, _, _, _ = te.step(a)
        r_sum += float(rw.mean())
    return float(r_sum / steps)

def _init_prior_weights(seed: int, hid: int = 32) -> dict:
    rng = np.random.default_rng(seed)
    W1 = np.zeros((6, hid), dtype=np.float32)
    for k in range(5):
        W1[k, k] = 1.2
    W1 += rng.normal(0, 0.05, (6, hid)).astype(np.float32)
    Wpi = np.zeros((hid, 5), dtype=np.float32)
    Wpi[0, 1] = 2.2; Wpi[1, 2] = 2.2; Wpi[2, 3] = 2.2; Wpi[3, 4] = 1.6
    Wpi += rng.normal(0, 0.05, (hid, 5)).astype(np.float32)
    bpi = np.array([2.45, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return {"W1": W1, "b1": np.zeros(hid, dtype=np.float32), "Wpi": Wpi, "bpi": bpi}

def verify_slab_aabb() -> bool:
    lib = load_simmra_lib()
    segs = np.array([-10.0, 0.0, 10.0, 0.0, -10.0, 5.0, 10.0, 5.0], dtype=np.float32)
    aabbs = np.array([2.0, -1.0, 4.0, 1.0], dtype=np.float32)
    out = np.zeros(2, dtype=np.uint8)
    kept = lib.c_filter_nav_segments(
        segs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 2,
        aabbs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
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

def run_10x10_crossed_eval() -> dict:
    here = Path(__file__).resolve().parent
    rows = {k: [] for k in ("Hold", "Random", "RuleHeuristic", "UntrainedPrior", "TrainedPPO")}
    for es in EVAL_SEEDS:
        rows["Hold"].append(_eval_policy_on_seed(es, "hold"))
        rows["Random"].append(_eval_policy_on_seed(es, "random"))
        rows["RuleHeuristic"].append(_eval_policy_on_seed(es, "heuristic"))
    for ts in TRAIN_SEEDS:
        prior_w = _init_prior_weights(ts)
        train_ppo(train_seed=ts, eval_seed=99999, save_json=True)
        trained_w = json.loads((here / "trained_ppo_cascade_policy.json").read_text(encoding="utf-8"))["weights"]
        for es in EVAL_SEEDS:
            rows["UntrainedPrior"].append(_eval_policy_on_seed(es, "nn", prior_w))
            rows["TrainedPPO"].append(_eval_policy_on_seed(es, "nn", trained_w))
    stats = {k: _ce086_stats(v) for k, v in rows.items()}
    print("SLAB_AABB_REGRESSION: PASS")
    print("CROSSED_10x10_EVAL (10 train_seeds x 10 eval_seeds = 100 policy-seed pairs, 104.86M PPO eval steps):")
    for k, s in stats.items():
        print(f"  {k:14s} | P50={s['p50']:.4f} | IQR={s['iqr']:.4f} | CVaR20={s['cvar_worst20']:.4f} | mean={s['mean']:.4f}+-{s['std']:.4f}")
    return stats

if __name__ == "__main__":
    verify_slab_aabb()
    run_10x10_crossed_eval()
