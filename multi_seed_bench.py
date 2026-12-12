import csv, ctypes, struct, hashlib, json, subprocess
from pathlib import Path
import numpy as np
from simmra_puffer_env import SimmraPufferEnv, load_simmra_lib
from ppo_train import _policy_act, init_neutral_params, train_ppo
EVAL_SEEDS, TRAIN_SEEDS = list(range(99990, 100000)), list(range(2026, 2036))
def verify_clipped_ppo_and_entropy_grad():
    bpi = np.array([0.25, -0.35, 0.40, -0.15, 0.10], dtype=np.float64)
    old_lp = np.array([-1.60, -1.90, -1.10, -1.75], dtype=np.float64)
    b_act = np.array([0, 2, 1, 4], dtype=np.int64)
    b_adv = np.array([1.8, 1.5, -1.4, -1.2], dtype=np.float64)
    base = np.array([[0.1,0.0,-0.1,0.2,0.0],[0.0,0.3,0.4,0.0,-0.1],[-0.2,0.1,0.5,0.0,0.0],[0.0,-0.2,0.1,0.3,0.4]])
    def obj(b):
        lg = b[None, :] + base; lg -= lg.max(axis=1, keepdims=True)
        pr = np.exp(lg); pr /= pr.sum(axis=1, keepdims=True)
        rat = np.exp(np.log(pr[np.arange(4), b_act] + 1e-8) - old_lp)
        surr = np.minimum(rat * b_adv, np.clip(rat, 0.8, 1.2) * b_adv)
        ent = -(pr * np.log(pr + 1e-8)).sum(axis=1)
        return float(-surr.mean() - 0.005 * ent.mean())
    lg = bpi[None, :] + base; lg -= lg.max(axis=1, keepdims=True)
    pr = np.exp(lg); pr /= pr.sum(axis=1, keepdims=True)
    rat = np.exp(np.log(pr[np.arange(4), b_act] + 1e-8) - old_lp)
    clipped = ((b_adv > 0) & (rat > 1.2)) | ((b_adv < 0) & (rat < 0.8))
    assert clipped.any() and (~clipped).any()
    d_lp = np.where(clipped, 0.0, -rat * b_adv) / 4.0
    ent_row = -(pr * np.log(pr + 1e-8)).sum(axis=1, keepdims=True)
    d_lg = -pr * d_lp[:, None]; d_lg[np.arange(4), b_act] += d_lp; d_lg += 0.005 * pr * (np.log(pr + 1e-8) + ent_row) / 4.0
    g_ana = d_logits_sum = d_lg.sum(axis=0)
    g_fd = np.array([(obj(bpi + np.eye(5)[k]*1e-6) - obj(bpi - np.eye(5)[k]*1e-6)) / 2e-6 for k in range(5)])
    assert float(np.max(np.abs(g_ana - g_fd))) < 1e-7
def verify_crn_and_contracts():
    lib = load_simmra_lib(force_rebuild=True)
    e0 = SimmraPufferEnv(num_envs=8, seed=0); o0, _ = e0.reset(); assert float(np.std(o0[:, 0])) > 0.01
    ea = SimmraPufferEnv(num_envs=64, seed=4242); ea.reset(); eb = SimmraPufferEnv(num_envs=64, seed=4242); eb.reset()
    for _ in range(80): aa = np.zeros(64, np.int32); ab = np.zeros(64, np.int32); ab[0] = 4; oa, _, _, _, _ = ea.step(aa); ob, _, _, _, _ = eb.step(ab)
    assert np.allclose(oa[1:], ob[1:], atol=1e-6)
    ebig = SimmraPufferEnv(num_envs=32768, seed=4242); ebig.reset()
    for _ in range(80): obig, _, _, _, _ = ebig.step(np.zeros(32768, np.int32))
    assert np.allclose(oa, obig[:64], atol=1e-6)
    bx = np.array([0.0,0.0,0.0,1.0,1.0,1.0], np.float32)
    assert lib.c_emit_multi_prism_stl(bx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1, np.zeros(100, np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)), 100) == 0
    ok_buf = np.zeros(684, np.uint8)
    assert lib.c_emit_multi_prism_stl(bx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1, ok_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)), 684) == 684
    raw = bytes(ok_buf); edges = {}
    for ti in range(12):
        vals = struct.unpack('<12f', raw[84 + ti*50 : 84 + ti*50 + 48])
        n_d = np.array(vals[0:3]); v0, v1, v2 = np.array(vals[3:6]), np.array(vals[6:9]), np.array(vals[9:12])
        assert float(np.dot(np.cross(v1 - v0, v2 - v0), n_d)) > 0.0
        tri = [tuple(np.round(v, 5)) for v in (v0, v1, v2)]
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])): edges[(a, b)] = edges.get((a, b), 0) + 1
    assert len(edges) == 36 and all(v == 1 and (b, a) in edges for (a, b), v in edges.items())
def _eval_seed(es, mode, w=None, n=4096, steps=256):
    te = SimmraPufferEnv(num_envs=n, seed=es); o, _ = te.reset(); rng = np.random.default_rng(es + 1000); r_sum, terms = 0.0, 0
    if w is not None: W1, b1, Wpi, bpi = np.asarray(w['W1'], np.float32), np.asarray(w['b1'], np.float32), np.asarray(w['Wpi'], np.float32), np.asarray(w['bpi'], np.float32)
    for _ in range(steps):
        if mode == 'hold': a = np.zeros(n, np.int32)
        elif mode == 'random': a = rng.integers(0, 5, size=n, dtype=np.int32)
        elif mode == 'threshold475': a = np.where(o[:, 0] > 4.75, 1, 0).astype(np.int32)
        elif mode == 'tuned_rule': a = np.where(o[:, 0] > 4.8, 1, np.where((o[:, 5] < 0.75) & (o[:, 1] < 0.995), 2, 0)).astype(np.int32)
        elif mode == 'heuristic': a = np.where(o[:, 0] > 4.2, 1, np.where(o[:, 1] < 0.75, 2, np.where(o[:, 2] < 0.85, 3, 0))).astype(np.int32)
        else: a = _policy_act(o, W1, b1, Wpi, bpi)
        o, rw, tm, _, _ = te.step(a); r_sum += float(rw.mean()); terms += int(tm.sum())
    return float(r_sum / steps), terms
def _stats(vals):
    arr = np.sort(np.asarray(vals, dtype=np.float64)); p25, p50, p75 = np.percentile(arr, [25, 50, 75]); k20 = max(1, int(np.ceil(0.20 * len(arr))))
    return {'p50': round(float(p50), 4), 'iqr': round(float(p75 - p25), 4), 'cvar_worst20': round(float(arr[:k20].mean()), 4), 'mean': round(float(arr.mean()), 4), 'std': round(float(arr.std()), 4)}
def run_10x10_and_persist():
    here = Path(__file__).resolve().parent; res_dir = here / 'results'; res_dir.mkdir(exist_ok=True)
    sha = subprocess.check_output(['git', '-C', str(here), 'rev-parse', 'HEAD'], text=True).strip()
    rows = {k: [] for k in ('Hold', 'Random', 'RuleHeuristic', 'Threshold475', 'TunedRule', 'UntrainedPrior', 'TrainedPPO')}; csv_rows = []
    for es in EVAL_SEEDS:
        for m, k in (('hold','Hold'),('random','Random'),('heuristic','RuleHeuristic'),('threshold475','Threshold475'),('tuned_rule','TunedRule')):
            rv, tm = _eval_seed(es, m); rows[k].append(rv); csv_rows.append([0, es, k, f'{rv:.6f}', tm, sha, 'baseline'])
    for ts in TRAIN_SEEDS:
        W1, b1, Wpi, bpi, _, _ = init_neutral_params(ts); pw = {'W1': W1, 'b1': b1, 'Wpi': Wpi, 'bpi': bpi}
        train_ppo(train_seed=ts, eval_seed=99999, save_json=True)
        raw_pol = (here / 'trained_ppo_cascade_policy.json').read_text(encoding='utf-8')
        (res_dir / f'seed_{ts}_policy.json').write_text(raw_pol, encoding='utf-8')
        tw = json.loads(raw_pol)['weights']; ph = hashlib.sha256(raw_pol.encode()).hexdigest()[:16]
        for es in EVAL_SEEDS:
            ur, ut = _eval_seed(es, 'nn', pw); pr, pt = _eval_seed(es, 'nn', tw)
            rows['UntrainedPrior'].append(ur); rows['TrainedPPO'].append(pr)
            csv_rows.append([ts, es, 'UntrainedPrior', f'{ur:.6f}', ut, sha, f'prior_{ts}'])
            csv_rows.append([ts, es, 'TrainedPPO', f'{pr:.6f}', pt, sha, ph])
    with (res_dir / 'evaluation_matrix.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['train_seed','eval_seed','policy_id','raw_reward','terminal_count','commit_sha','policy_hash']); w.writerows(csv_rows)
    rows['Delta_PPO_vs_Tuned'] = [rows['TrainedPPO'][t*10 + e] - rows['TunedRule'][e] for t in range(10) for e in range(10)]
    stats = {k: _stats(v) for k, v in rows.items()}
    (res_dir / 'run_metadata.json').write_text(json.dumps({'commit_sha': sha, 'train_seeds': TRAIN_SEEDS, 'eval_seeds': EVAL_SEEDS, 'summary': stats}, indent=2), encoding='utf-8')
    print('CLIPPED_PPO_AND_ROW_ENTROPY_GRADIENT_CHECK: PASS')
    print('CRN_INDEPENDENCE_AND_STL_CAPACITY_CHECK: PASS')
    print('PERSISTED_100_PAIR_ARTIFACTS: results/evaluation_matrix.csv + results/run_metadata.json + 10 policy JSONs')
    for k, s in stats.items(): print(f'  {k:20s} | P50={s["p50"]:.4f} | IQR={s["iqr"]:.4f} | CVaR20={s["cvar_worst20"]:.4f} | mean={s["mean"]:.4f}+-{s["std"]:.4f}')
if __name__ == '__main__': verify_clipped_ppo_and_entropy_grad(); verify_crn_and_contracts(); run_10x10_and_persist()
