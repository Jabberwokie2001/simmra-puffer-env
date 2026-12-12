import ctypes, json
from pathlib import Path
import numpy as np
from simmra_puffer_env import SimmraPufferEnv, load_simmra_lib
from ppo_train import _policy_act, init_neutral_params, train_ppo

EVAL_SEEDS = list(range(99990, 100000))
TRAIN_SEEDS = list(range(2026, 2036))

def verify_policy_gradient_sign() -> bool:
    bpi = np.array([0.1, -0.2, 0.3, -0.1, 0.05], dtype=np.float64)
    b_act = np.array([1, 0, 2, 4], dtype=np.int64)
    b_adv = np.array([1.5, -0.8, 0.4, 2.0], dtype=np.float64)
    def loss_fn(b):
        lg = b[None, :].repeat(4, axis=0)
        lg -= lg.max(axis=1, keepdims=True)
        pr = np.exp(lg); pr /= pr.sum(axis=1, keepdims=True)
        return -float(np.mean(pr[np.arange(4), b_act] * b_adv))
    lg = bpi[None, :].repeat(4, axis=0)
    lg -= lg.max(axis=1, keepdims=True)
    pr = np.exp(lg); pr /= pr.sum(axis=1, keepdims=True)
    d_lp = -pr[np.arange(4), b_act] * b_adv / 4.0
    d_logits = -pr * d_lp[:, None]
    d_logits[np.arange(4), b_act] += d_lp
    grad_analytic = d_logits.sum(axis=0)
    eps = 1e-6
    grad_fd = np.zeros(5, dtype=np.float64)
    for k in range(5):
        bp, bm = bpi.copy(), bpi.copy()
        bp[k] += eps; bm[k] -= eps
        grad_fd[k] = (loss_fn(bp) - loss_fn(bm)) / (2.0 * eps)
    err = float(np.max(np.abs(grad_analytic - grad_fd)))
    assert err < 1e-7, f'Policy gradient finite-diff mismatch: err={err}'
    return True

def verify_geometry() -> bool:
    lib = load_simmra_lib()
    segs = np.array([-10.0, 0.0, 10.0, 0.0, -10.0, 5.0, 10.0, 5.0], dtype=np.float32)
    aabbs = np.array([2.0, -1.0, 4.0, 1.0], dtype=np.float32)
    out = np.zeros(2, dtype=np.uint8)
    kept = lib.c_filter_nav_segments(segs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 2, aabbs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1, out.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)))
    assert kept == 1 and out[0] == 0 and out[1] == 1
    return True

def _eval_policy_on_seed(eval_seed: int, mode: str, weights: dict | None = None, num_envs: int = 4096, steps: int = 256) -> float:
    te = SimmraPufferEnv(num_envs=num_envs, seed=eval_seed)
    o, _ = te.reset()
    rng = np.random.default_rng(eval_seed + 1000)
    r_sum = 0.0
    if weights is not None:
        W1 = np.asarray(weights['W1'], dtype=np.float32); b1 = np.asarray(weights['b1'], dtype=np.float32)
        Wpi = np.asarray(weights['Wpi'], dtype=np.float32); bpi = np.asarray(weights['bpi'], dtype=np.float32)
    for _ in range(steps):
        if mode == 'hold': a = np.zeros(num_envs, dtype=np.int32)
        elif mode == 'random': a = rng.integers(0, 5, size=num_envs, dtype=np.int32)
        elif mode == 'threshold475': a = np.where(o[:, 0] > 4.75, 1, 0).astype(np.int32)
        elif mode == 'heuristic': a = np.where(o[:, 0] > 4.2, 1, np.where(o[:, 1] < 0.75, 2, np.where(o[:, 2] < 0.85, 3, 0))).astype(np.int32)
        else: a = _policy_act(o, W1, b1, Wpi, bpi)
        o, rw, _, _, _ = te.step(a)
        r_sum += float(rw.mean())
    return float(r_sum / steps)

def _ce086_stats(vals: list[float]) -> dict:
    arr = np.sort(np.asarray(vals, dtype=np.float64))
    p25, p50, p75 = np.percentile(arr, [25, 50, 75])
    k20 = max(1, int(np.ceil(0.20 * len(arr))))
    return {'p50': round(float(p50), 4), 'iqr': round(float(p75 - p25), 4), 'cvar_worst20': round(float(arr[:k20].mean()), 4), 'mean': round(float(arr.mean()), 4), 'std': round(float(arr.std()), 4)}

def run_10x10_crossed_eval() -> dict:
    here = Path(__file__).resolve().parent
    rows = {k: [] for k in ('Hold', 'Random', 'RuleHeuristic', 'Threshold475', 'UntrainedPrior', 'TrainedPPO')}
    for es in EVAL_SEEDS:
        rows['Hold'].append(_eval_policy_on_seed(es, 'hold'))
        rows['Random'].append(_eval_policy_on_seed(es, 'random'))
        rows['RuleHeuristic'].append(_eval_policy_on_seed(es, 'heuristic'))
        rows['Threshold475'].append(_eval_policy_on_seed(es, 'threshold475'))
    for ts in TRAIN_SEEDS:
        W1, b1, Wpi, bpi, _, _ = init_neutral_params(ts)
        prior_w = {'W1': W1, 'b1': b1, 'Wpi': Wpi, 'bpi': bpi}
        train_ppo(train_seed=ts, eval_seed=99999, save_json=True)
        trained_w = json.loads((here / 'trained_ppo_cascade_policy.json').read_text(encoding='utf-8'))['weights']
        for es in EVAL_SEEDS:
            rows['UntrainedPrior'].append(_eval_policy_on_seed(es, 'nn', prior_w))
            rows['TrainedPPO'].append(_eval_policy_on_seed(es, 'nn', trained_w))
    rows['Delta_PPO_vs_Thr475'] = [rows['TrainedPPO'][t * len(EVAL_SEEDS) + e] - rows['Threshold475'][e] for t in range(len(TRAIN_SEEDS)) for e in range(len(EVAL_SEEDS))]
    stats = {k: _ce086_stats(v) for k, v in rows.items()}
    print('GRADIENT_CHECK: PASS')
    print('SLAB_AABB_REGRESSION: PASS')
    print('CROSSED_10x10_EVAL (10 train_seeds x 10 eval_seeds = 100 policy-seed pairs, 104.86M PPO eval steps):')
    for k, s in stats.items():
        print(f'  {k:20s} | P50={s["p50"]:.4f} | IQR={s["iqr"]:.4f} | CVaR20={s["cvar_worst20"]:.4f} | mean={s["mean"]:.4f}+-{s["std"]:.4f}')
    return stats

if __name__ == '__main__':
    verify_policy_gradient_sign()
    verify_geometry()
    run_10x10_crossed_eval()
