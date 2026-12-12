# CE-751P-PPO | Zero-Dependency NumPy + Rust C-ABI End-to-End PPO Trainer
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simmra_puffer_env import SimmraPufferEnv

ACTION_NAMES = ["Hold", "DeployBarrier", "DispatchMicrogrid", "GreenWaveTransit", "SubmergeKelp"]

def _featurize(obs: np.ndarray) -> np.ndarray:
    return np.column_stack([
        (obs[:, 0] - 4.0) * 1.5,
        (0.75 - obs[:, 1]) * 3.0,
        (0.85 - obs[:, 2]) * 3.0,
        (0.85 - obs[:, 3]) * 3.0,
        obs[:, 4] - 0.5,
        (obs[:, 5] - 0.5) * 2.0,
    ]).astype(np.float32)

def _policy_act(obs: np.ndarray, W1: np.ndarray, b1: np.ndarray, Wpi: np.ndarray, bpi: np.ndarray) -> np.ndarray:
    x = _featurize(obs)
    h = np.tanh(x @ W1 + b1)
    logits = h @ Wpi + bpi
    return np.argmax(logits, axis=1).astype(np.int32)

def init_neutral_params(seed: int, hid: int = 32) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0.0, 0.15, (6, hid)).astype(np.float32)
    b1 = np.zeros(hid, dtype=np.float32)
    Wpi = rng.normal(0.0, 0.05, (hid, 5)).astype(np.float32)
    bpi = np.zeros(5, dtype=np.float32)
    Wv = rng.normal(0.0, 0.08, (hid, 1)).astype(np.float32)
    bv = np.array([0.9], dtype=np.float32)
    return [W1, b1, Wpi, bpi, Wv, bv]

def _cib_coupled_reward(raw_rew: np.ndarray, obs: np.ndarray, cib_weight: float) -> np.ndarray:
    hope_margin = np.clip((obs[:, 1] + obs[:, 2] + obs[:, 3]) / 3.0 - 0.72, -0.25, 0.25)
    flood_safe = np.where(obs[:, 0] <= 4.2, 0.05, -0.08 * (obs[:, 0] - 4.2))
    return raw_rew + cib_weight * (hope_margin + flood_safe).astype(np.float32)

def train_ppo(num_envs: int = 4096, horizon: int = 32, epochs: int = 120, hid: int = 32, lr: float = 4e-3, cib_weight: float = 0.04, train_seed: int = 2026, eval_seed: int = 99999, save_json: bool = True) -> dict:
    rng = np.random.default_rng(train_seed)
    env = SimmraPufferEnv(num_envs=num_envs, seed=train_seed)
    obs, _ = env.reset()
    params = init_neutral_params(train_seed, hid)
    W1, b1, Wpi, bpi, Wv, bv = params
    n_params = sum(p.size for p in params)
    m_adam = [np.zeros_like(p) for p in params]; v_adam = [np.zeros_like(p) for p in params]

    obs_b = np.zeros((horizon, num_envs, 6), dtype=np.float32)
    act_b = np.zeros((horizon, num_envs), dtype=np.int32)
    logp_b = np.zeros((horizon, num_envs), dtype=np.float32)
    rew_b = np.zeros((horizon, num_envs), dtype=np.float32)
    done_b = np.zeros((horizon, num_envs), dtype=np.float32)
    val_b = np.zeros((horizon, num_envs), dtype=np.float32)

    t_start = time.perf_counter()
    idx_n = np.arange(num_envs)
    for ep in range(1, epochs + 1):
        for t in range(horizon):
            x = _featurize(obs)
            obs_b[t] = x
            h = np.tanh(x @ W1 + b1)
            logits = h @ Wpi + bpi
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits); probs /= probs.sum(axis=1, keepdims=True)
            cdf = np.cumsum(probs, axis=1)
            u = rng.random((num_envs, 1), dtype=np.float32)
            acts = np.clip((u > cdf).sum(axis=1), 0, 4).astype(np.int32)
            act_b[t] = acts
            logp_b[t] = np.log(probs[idx_n, acts] + 1e-8)
            val_b[t] = (h @ Wv + bv).ravel()
            obs, r_raw, d, _, info = env.step(acts)
            rew_b[t] = _cib_coupled_reward(r_raw, info["terminal_observation"], cib_weight)
            done_b[t] = d

        next_v = (np.tanh(_featurize(obs) @ W1 + b1) @ Wv + bv).ravel()
        adv = np.zeros_like(rew_b); gae = np.zeros(num_envs, dtype=np.float32)
        for t in reversed(range(horizon)):
            nt = 1.0 - done_b[t]
            nv = next_v if t == horizon - 1 else val_b[t + 1]
            gae = (rew_b[t] + 0.99 * nv * nt - val_b[t]) + 0.94 * nt * gae
            adv[t] = gae
        ret = (adv + val_b).reshape(-1)
        b_obs = obs_b.reshape(-1, 6); b_act = act_b.reshape(-1); b_lp = logp_b.reshape(-1)
        b_adv = adv.reshape(-1); b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        N = b_obs.shape[0]; rows = np.arange(N)

        for sub in range(4):
            h = np.tanh(b_obs @ W1 + b1)
            logits = h @ Wpi + bpi; logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits); probs /= probs.sum(axis=1, keepdims=True)
            new_lp = np.log(probs[rows, b_act] + 1e-8)
            ratio = np.exp(new_lp - b_lp)
            clipped = ((b_adv > 0) & (ratio > 1.2)) | ((b_adv < 0) & (ratio < 0.8))
            d_lp = np.where(clipped, 0.0, -ratio * b_adv) / N
            d_logits = -probs * d_lp[:, None]; d_logits[rows, b_act] += d_lp
            ent_row = -(probs * np.log(probs + 1e-8)).sum(axis=1, keepdims=True)
            d_logits += 0.005 * probs * (np.log(probs + 1e-8) + ent_row) / N
            v_pred = (h @ Wv + bv).ravel()
            d_v = 0.5 * (v_pred - ret)[:, None] / N
            gWpi = h.T @ d_logits; gbpi = d_logits.sum(axis=0); gWv = h.T @ d_v; gbv = d_v.sum(axis=0)
            dh = (d_logits @ Wpi.T + d_v @ Wv.T) * (1.0 - h * h); gW1 = b_obs.T @ dh; gb1 = dh.sum(axis=0)
            step_n = (ep - 1) * 4 + sub + 1
            for idx, (pr, gr) in enumerate(zip(params, [gW1, gb1, gWpi, gbpi, gWv, gbv])):
                m_adam[idx] = 0.9 * m_adam[idx] + 0.1 * gr; v_adam[idx] = 0.999 * v_adam[idx] + 0.001 * (gr * gr)
                pr -= lr * (m_adam[idx] / (1.0 - 0.9 ** step_n)) / (np.sqrt(v_adam[idx] / (1.0 - 0.999 ** step_n)) + 1e-8)

    train_s = time.perf_counter() - t_start
    tot_steps = num_envs * horizon * epochs

    def _eval_unseen(mode: str) -> tuple[float, int]:
        te = SimmraPufferEnv(num_envs=num_envs, seed=eval_seed)
        o, _ = te.reset()
        r_sum, terms = 0.0, 0
        for _ in range(256):
            if mode == "hold":
                a = np.zeros(num_envs, dtype=np.int32)
            elif mode == "threshold475":
                a = np.where(o[:, 0] > 4.75, 1, 0).astype(np.int32)
            elif mode == "heuristic":
                a = np.where(o[:, 0] > 4.2, 1, np.where(o[:, 1] < 0.75, 2, np.where(o[:, 2] < 0.85, 3, 0))).astype(np.int32)
            else:
                a = _policy_act(o, W1, b1, Wpi, bpi)
            o, rw, tm, _, _ = te.step(a)
            r_sum += float(rw.mean()); terms += int(tm.sum())
        return float(r_sum / 256.0), terms

    hold_r, hold_t = _eval_unseen("hold")
    thr_r, _ = _eval_unseen("threshold475")
    heur_r, _ = _eval_unseen("heuristic")
    ppo_r, ppo_t = _eval_unseen("ppo")

    out = {
        "ce_id": "CE-751P-PPO",
        "status": "PASS" if ppo_r >= thr_r else "FAIL",
        "n_params": n_params,
        "train_steps": tot_steps,
        "train_sps": int(tot_steps / max(1e-6, train_s)),
        "cib_hope_weight": cib_weight,
        "train_seed": train_seed,
        "unseen_seed": eval_seed,
        "unseen_hold_reward": hold_r,
        "unseen_threshold475_reward": thr_r,
        "unseen_heuristic_reward": heur_r,
        "unseen_ppo_reward": ppo_r,
        "unseen_hold_terminals": hold_t,
        "unseen_ppo_terminals": ppo_t,
        "weights": {"W1": np.round(W1, 5).tolist(), "b1": np.round(b1, 5).tolist(), "Wpi": np.round(Wpi, 5).tolist(), "bpi": np.round(bpi, 5).tolist()},
    }
    if save_json:
        (Path(__file__).resolve().parent / "trained_ppo_cascade_policy.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return {k: v for k, v in out.items() if k != "weights"}


if __name__ == "__main__":
    print(json.dumps(train_ppo(), indent=2))
