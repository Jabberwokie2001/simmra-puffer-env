// CE-751P | SIMMRA Civil-Resilience Surrogate Kernel (Lumped 1D Continuity-Discharge + 48V Wh Balance)
use std::slice;
#[repr(C)] pub struct SimmraVec { pub n_envs: usize, pub seed: u64, pub step: u64, pub obs: *mut f32, pub term_obs: *mut f32, pub actions: *const i32, pub rewards: *mut f32, pub terminals: *mut u8 }
#[inline] fn rng(s: &mut u64) -> f32 { let mut x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; *s = x; ((x >> 11) as f32) * (1.0 / 9007199254740992.0) }
#[inline] fn crng(seed: u64, step: u64, env_id: usize, chan: u64) -> f32 { let mut z = seed.wrapping_add(step.wrapping_mul(0x9E3779B97F4A7C15)).wrapping_add((env_id as u64).wrapping_mul(0xBF58476D1CE4E5B9)).wrapping_add(chan.wrapping_mul(0x94D049BB133111EB)); z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9); z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB); z ^= z >> 31; ((z >> 11) as f32) * (1.0 / 9007199254740992.0) }
#[inline] fn step_chunk(o_ch: &mut [f32], to_ch: &mut [f32], a_ch: &[i32], r_ch: &mut [f32], t_ch: &mut [u8], base_seed: u64, step_id: u64, env_offset: usize) {
    let (dt, area, manning_inv, s0_sqrt) = (300.0_f32, 2_400_000.0_f32, 1.0_f32 / 0.032_f32, 0.02_f32);
    for i in 0..a_ch.len() {
        let gid = env_offset + i; let b = i * 6; let h = o_ch[b];
        let q_in = 850.0 + 1450.0 * crng(base_seed, step_id, gid, 0);
        let q_manning = manning_inv * (180.0 * h) * h.powf(0.6667) * s0_sqrt;
        let q_barrier = if a_ch[i] == 1 { 420.0 } else { 0.0 };
        o_ch[b] = (h + ((q_in - q_manning - q_barrier) * dt) / area).clamp(1.80, 6.50);
        let p_net_w = (if a_ch[i] == 2 { 320.0 } else { 90.0 }) - (if o_ch[b] > 4.20 { 260.0 } else { 140.0 });
        o_ch[b+1] = (o_ch[b+1] + (p_net_w * (dt / 3600.0)) / 2400.0).clamp(0.0, 1.0);
        let open_brg = [4.85_f32, 5.10, 5.20, 5.30, 5.60].iter().filter(|&&c| o_ch[b] <= c).count() as f32;
        o_ch[b+2] = ((open_brg / 5.0) * if a_ch[i] == 3 { 1.15 } else { 1.0 }).clamp(0.0, 1.0);
        let wtp_ok = o_ch[b] <= 4.95 && o_ch[b+1] >= 0.35;
        let d_hosp = if wtp_ok { if a_ch[i] == 4 { 5.0 / 240.0 } else { 1.0 / 240.0 } } else { -5.0 / 240.0 };
        o_ch[b+3] = (o_ch[b+3] + d_hosp).clamp(0.0, 1.0);
        o_ch[b+4] = if o_ch[b] > 4.85 { 2.0 } else if o_ch[b+1] < 0.45 { 1.0 } else { 0.0 };
        o_ch[b+5] += 1.0 / 72.0;
        let u_cost = if a_ch[i] > 0 { 0.05 } else { 0.0 };
        r_ch[i] = 0.40 * o_ch[b+3] + 0.35 * o_ch[b+2] + 0.25 * o_ch[b+1] - u_cost;
        to_ch[b..b+6].copy_from_slice(&o_ch[b..b+6]);
        let done = o_ch[b+5] >= 1.0 || o_ch[b+3] <= 0.0; t_ch[i] = if done { 1 } else { 0 };
        if done { o_ch[b] = 3.05 + 0.70 * crng(base_seed, step_id, gid, 1); o_ch[b+1] = 0.85; o_ch[b+2] = 1.0; o_ch[b+3] = 1.0; o_ch[b+4] = 0.0; o_ch[b+5] = 0.0; }
    }
}
#[unsafe(no_mangle)] pub unsafe extern "C" fn c_reset(env: *mut SimmraVec) { let e = unsafe { &mut *env }; e.step = 0; let obs = unsafe { slice::from_raw_parts_mut(e.obs, e.n_envs * 6) }; let tobs = unsafe { slice::from_raw_parts_mut(e.term_obs, e.n_envs * 6) }; let term = unsafe { slice::from_raw_parts_mut(e.terminals, e.n_envs) }; for i in 0..e.n_envs { let b = i * 6; obs[b] = 3.05 + 0.70 * crng(e.seed, 0, i, 2); obs[b+1] = 0.85; obs[b+2] = 1.0; obs[b+3] = 1.0; obs[b+4] = 0.0; obs[b+5] = 0.0; term[i] = 0; } tobs.copy_from_slice(obs); }
#[unsafe(no_mangle)] pub unsafe extern "C" fn c_step(env: *mut SimmraVec) { let e = unsafe { &mut *env }; let n_envs = e.n_envs; let obs = unsafe { slice::from_raw_parts_mut(e.obs, n_envs * 6) }; let tobs = unsafe { slice::from_raw_parts_mut(e.term_obs, n_envs * 6) }; let act = unsafe { slice::from_raw_parts(e.actions, n_envs) }; let rew = unsafe { slice::from_raw_parts_mut(e.rewards, n_envs) }; let term = unsafe { slice::from_raw_parts_mut(e.terminals, n_envs) }; let (base_seed, step_id) = (e.seed, e.step); if n_envs < 32768 { step_chunk(obs, tobs, act, rew, term, base_seed, step_id, 0); } else { let nth = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8); let chunk = (n_envs + nth - 1) / nth; std::thread::scope(|sc| { for (tid, (((o_ch, to_ch), a_ch), (r_ch, t_ch))) in obs.chunks_mut(chunk * 6).zip(tobs.chunks_mut(chunk * 6)).zip(act.chunks(chunk)).zip(rew.chunks_mut(chunk).zip(term.chunks_mut(chunk))).enumerate() { let env_off = tid * chunk; sc.spawn(move || { step_chunk(o_ch, to_ch, a_ch, r_ch, t_ch, base_seed, step_id, env_off); }); } }); } e.step = step_id.wrapping_add(1); }
pub struct PpoStats { pub sps: f64, pub uptime_ms: f64, pub ep_return: f32, pub v_loss: f32, pub entropy: f32, pub kl: f32, pub clipfrac: f32 }

#[unsafe(no_mangle)]
pub unsafe extern "C" fn c_train_ppo(n_envs: usize, horizon: usize, epochs: usize, lr: f32, out: *mut PpoStats) {
    let t0 = std::time::Instant::now();
    let mut seed: u64 = 2026;
    let (mut w1, mut b1) = ([0.0_f32; 192], [0.0_f32; 32]);
    let (mut wpi, mut bpi) = ([0.0_f32; 160], [0.0_f32; 5]);
    let (mut wv, mut bv) = ([0.0_f32; 32], 0.0_f32);
    for w in &mut w1 { *w = (rng(&mut seed) - 0.5) * 0.5; }
    for w in &mut wpi { *w = (rng(&mut seed) - 0.5) * 0.2; }
    for w in &mut wv { *w = (rng(&mut seed) - 0.5) * 0.2; }
    let (mut mw1, mut vw1, mut mb1, mut vb1) = ([0.0_f32; 192], [0.0_f32; 192], [0.0_f32; 32], [0.0_f32; 32]);
    let (mut mwpi, mut vwpi, mut mbpi, mut vbpi) = ([0.0_f32; 160], [0.0_f32; 160], [0.0_f32; 5], [0.0_f32; 5]);
    let (mut mwv, mut vwv, mut mbv, mut vbv) = ([0.0_f32; 32], [0.0_f32; 32], 0.0_f32, 0.0_f32);

    let batch = horizon * n_envs;
    let mut obs = vec![0.0_f32; n_envs * 6];
    let mut tobs = vec![0.0_f32; n_envs * 6];
    let mut act = vec![0_i32; n_envs];
    let mut rew = vec![0.0_f32; n_envs];
    let mut term = vec![0_u8; n_envs];
    let mut pol_rng: u64 = 0x9E3779B97F4A7C15;
    let mut sv = SimmraVec { n_envs, seed, step: 0, obs: obs.as_mut_ptr(), term_obs: tobs.as_mut_ptr(), actions: act.as_ptr(), rewards: rew.as_mut_ptr(), terminals: term.as_mut_ptr() };
    unsafe { c_reset(&mut sv); }

    let (mut b_obs, mut b_act, mut b_lp, mut b_rew, mut b_dn, mut b_val) = (vec![0.0_f32; batch*6], vec![0_usize; batch], vec![0.0_f32; batch], vec![0.0_f32; batch], vec![0.0_f32; batch], vec![0.0_f32; batch]);
    let (mut adv, mut ret, mut ep_ret) = (vec![0.0_f32; batch], vec![0.0_f32; batch], vec![0.0_f32; n_envs]);
    let (mut ret_sum, mut ret_cnt, mut last_vloss, mut last_ent, mut last_kl, mut last_cf) = (0.0_f32, 0_u32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);

    for ep in 1..=epochs {
        for t in 0..horizon {
            for i in 0..n_envs {
                let idx = t * n_envs + i; let ob = &obs[i*6..i*6+6];
                b_obs[idx*6..idx*6+6].copy_from_slice(ob);
                let mut h = [0.0_f32; 32];
                for j in 0..32 { let mut s = b1[j]; for k in 0..6 { s += ob[k] * w1[k*32+j]; } h[j] = s.tanh(); }
                let (mut lg, mut mx) = ([0.0_f32; 5], -1e9_f32);
                for a in 0..5 { let mut s = bpi[a]; for j in 0..32 { s += h[j] * wpi[j*5+a]; } lg[a] = s; if s > mx { mx = s; } }
                let (mut pr, mut ps) = ([0.0_f32; 5], 0.0_f32);
                for a in 0..5 { pr[a] = (lg[a] - mx).exp(); ps += pr[a]; }
                let u = rng(&mut pol_rng) * ps; let (mut cdf, mut chosen) = (0.0_f32, 4_usize);
                for a in 0..5 { cdf += pr[a]; if u <= cdf { chosen = a; break; } }
                act[i] = chosen as i32; b_act[idx] = chosen; b_lp[idx] = (pr[chosen] / ps + 1e-8).ln();
                let mut v = bv; for j in 0..32 { v += h[j] * wv[j]; } b_val[idx] = v;
            }
            unsafe { c_step(&mut sv); }
            for i in 0..n_envs {
                let idx = t * n_envs + i; b_rew[idx] = rew[i]; b_dn[idx] = term[i] as f32; ep_ret[i] += rew[i];
                if term[i] > 0 { ret_sum += ep_ret[i]; ret_cnt += 1; ep_ret[i] = 0.0; }
            }
        }
        for i in 0..n_envs {
            let ob = &obs[i*6..i*6+6]; let mut h = [0.0_f32; 32];
            for j in 0..32 { let mut s = b1[j]; for k in 0..6 { s += ob[k] * w1[k*32+j]; } h[j] = s.tanh(); }
            let mut nv = bv; for j in 0..32 { nv += h[j] * wv[j]; }
            let mut gae = 0.0_f32;
            for t in (0..horizon).rev() {
                let idx = t * n_envs + i; let nt = 1.0 - b_dn[idx];
                let next_v = if t + 1 == horizon { nv } else { b_val[(t+1)*n_envs + i] };
                gae = (b_rew[idx] + 0.99 * next_v * nt - b_val[idx]) + 0.94 * nt * gae;
                adv[idx] = gae; ret[idx] = gae + b_val[idx];
            }
        }
        let mean_a = adv.iter().sum::<f32>() / (batch as f32);
        let std_a = (adv.iter().map(|x| (x - mean_a)*(x - mean_a)).sum::<f32>() / (batch as f32)).sqrt() + 1e-8;
        let inv_n = 1.0 / (batch as f32);

        let nth = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(16);
        let chunk = (batch + nth - 1) / nth;
        for sub in 0..4 {
            let partials: Vec<_> = std::thread::scope(|sc| {
                (0..nth).map(|tid| {
                    let lo = tid * chunk; let hi = (lo + chunk).min(batch);
                    let (b_obs, b_act, b_lp, adv, ret) = (&b_obs, &b_act, &b_lp, &adv, &ret);
                    sc.spawn(move || {
                        let (mut gw1, mut gb1, mut gwpi, mut gbpi, mut gwv, mut gbv) = ([0.0_f32; 192], [0.0_f32; 32], [0.0_f32; 160], [0.0_f32; 5], [0.0_f32; 32], 0.0_f32);
                        let (mut vl_s, mut ent_s, mut kl_s, mut cf_s) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                        for idx in lo..hi {
                            let ob = &b_obs[idx*6..idx*6+6]; let a_sel = b_act[idx]; let na = (adv[idx] - mean_a) / std_a;
                            let mut h = [0.0_f32; 32];
                            for j in 0..32 { let mut s = b1[j]; for k in 0..6 { s += ob[k] * w1[k*32+j]; } h[j] = s.tanh(); }
                            let (mut lg, mut mx) = ([0.0_f32; 5], -1e9_f32);
                            for a in 0..5 { let mut s = bpi[a]; for j in 0..32 { s += h[j] * wpi[j*5+a]; } lg[a] = s; if s > mx { mx = s; } }
                            let (mut pr, mut ps) = ([0.0_f32; 5], 0.0_f32);
                            for a in 0..5 { pr[a] = (lg[a] - mx).exp(); ps += pr[a]; }
                            for a in 0..5 { pr[a] /= ps; }
                            let nlp = (pr[a_sel] + 1e-8).ln(); let ratio = (nlp - b_lp[idx]).exp();
                            let clip = (na > 0.0 && ratio > 1.2) || (na < 0.0 && ratio < 0.8);
                            let dlp = if clip { 0.0 } else { -ratio * na * inv_n };
                            let mut ent = 0.0_f32; for a in 0..5 { ent -= pr[a] * (pr[a] + 1e-8).ln(); }
                            let mut dlg = [0.0_f32; 5];
                            for a in 0..5 { let ind = if a == a_sel { 1.0 } else { 0.0 }; dlg[a] = (ind - pr[a]) * dlp + 0.01 * pr[a] * ((pr[a] + 1e-8).ln() + ent) * inv_n; }
                            let mut vp = bv; for j in 0..32 { vp += h[j] * wv[j]; }
                            let dv = 0.5 * (vp - ret[idx]) * inv_n;
                            vl_s += 0.5 * (vp - ret[idx]) * (vp - ret[idx]); ent_s += ent; kl_s += b_lp[idx] - nlp; if (ratio - 1.0).abs() > 0.2 { cf_s += 1.0; }
                            gbv += dv; for a in 0..5 { gbpi[a] += dlg[a]; }
                            for j in 0..32 {
                                gwv[j] += h[j] * dv; let mut dh = dv * wv[j];
                                for a in 0..5 { gwpi[j*5+a] += h[j] * dlg[a]; dh += dlg[a] * wpi[j*5+a]; }
                                let dtanh = dh * (1.0 - h[j]*h[j]); gb1[j] += dtanh;
                                for k in 0..6 { gw1[k*32+j] += ob[k] * dtanh; }
                            }
                        }
                        (gw1, gb1, gwpi, gbpi, gwv, gbv, vl_s, ent_s, kl_s, cf_s)
                    })
                }).collect::<Vec<_>>().into_iter().map(|jh| jh.join().unwrap()).collect()
            });
            let (mut gw1, mut gb1, mut gwpi, mut gbpi, mut gwv, mut gbv) = ([0.0_f32; 192], [0.0_f32; 32], [0.0_f32; 160], [0.0_f32; 5], [0.0_f32; 32], 0.0_f32);
            let (mut vl_s, mut ent_s, mut kl_s, mut cf_s) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
            for p in partials {
                for i in 0..192 { gw1[i] += p.0[i]; } for i in 0..32 { gb1[i] += p.1[i]; gwv[i] += p.4[i]; }
                for i in 0..160 { gwpi[i] += p.2[i]; } for i in 0..5 { gbpi[i] += p.3[i]; }
                gbv += p.5; vl_s += p.6; ent_s += p.7; kl_s += p.8; cf_s += p.9;
            }
            let st = (ep * 4 - 3 + sub) as f32; let (bc1, bc2) = (1.0 - 0.9_f32.powf(st), 1.0 - 0.999_f32.powf(st));
            let adam = |p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32]| {
                for i in 0..p.len() { m[i] = 0.9*m[i] + 0.1*g[i]; v[i] = 0.999*v[i] + 0.001*g[i]*g[i]; p[i] -= lr * (m[i]/bc1) / ((v[i]/bc2).sqrt() + 1e-8); }
            };
            adam(&mut w1, &gw1, &mut mw1, &mut vw1); adam(&mut b1, &gb1, &mut mb1, &mut vb1);
            adam(&mut wpi, &gwpi, &mut mwpi, &mut vwpi); adam(&mut bpi, &gbpi, &mut mbpi, &mut vbpi);
            adam(&mut wv, &gwv, &mut mwv, &mut vwv);
            mbv = 0.9*mbv + 0.1*gbv; vbv = 0.999*vbv + 0.001*gbv*gbv; bv -= lr * (mbv/bc1) / ((vbv/bc2).sqrt() + 1e-8);
            last_vloss = vl_s * inv_n; last_ent = ent_s * inv_n; last_kl = kl_s * inv_n; last_cf = cf_s * inv_n;
        }
    }
    let dt = t0.elapsed().as_secs_f64(); let tot = (n_envs * horizon * epochs) as f64;
    unsafe { *out = PpoStats { sps: tot / dt, uptime_ms: dt * 1000.0, ep_return: if ret_cnt > 0 { ret_sum / (ret_cnt as f32) } else { 0.0 }, v_loss: last_vloss, entropy: last_ent, kl: last_kl, clipfrac: last_cf }; }
}


#[inline]
fn seg_aabb_hit(x0: f32, y0: f32, x1: f32, y1: f32, minx: f32, miny: f32, maxx: f32, maxy: f32) -> bool {
    let (dx, dy) = (x1 - x0, y1 - y0);
    let (mut tmin, mut tmax) = (0.0_f32, 1.0_f32);
    for (p0, d, lo, hi) in [(x0, dx, minx, maxx), (y0, dy, miny, maxy)] {
        if d.abs() < 1e-12 {
            if p0 < lo || p0 > hi { return false; }
        } else {
            let inv = 1.0 / d;
            let (mut t1, mut t2) = ((lo - p0) * inv, (hi - p0) * inv);
            if t1 > t2 { std::mem::swap(&mut t1, &mut t2); }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax { return false; }
        }
    }
    true
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn c_filter_nav_segments(
    segs: *const f32, n_segs: usize,
    aabbs: *const f32, n_aabbs: usize,
    out_valid: *mut u8
) -> usize {
    let s = unsafe { std::slice::from_raw_parts(segs, n_segs * 4) };
    let b = unsafe { std::slice::from_raw_parts(aabbs, n_aabbs * 4) };
    let o = unsafe { std::slice::from_raw_parts_mut(out_valid, n_segs) };
    let mut kept = 0usize;
    for i in 0..n_segs {
        let (x0, y0, x1, y1) = (s[i*4], s[i*4+1], s[i*4+2], s[i*4+3]);
        let mut hit = false;
        for j in 0..n_aabbs {
            if seg_aabb_hit(x0, y0, x1, y1, b[j*4], b[j*4+1], b[j*4+2], b[j*4+3]) {
                hit = true;
                break;
            }
        }
        o[i] = if hit { 0 } else { kept += 1; 1 };
    }
    kept
}
#[unsafe(no_mangle)] pub unsafe extern "C" fn c_emit_multi_prism_stl(boxes: *const f32, n_boxes: usize, out_buf: *mut u8, out_capacity: usize) -> usize {
    if boxes.is_null() || out_buf.is_null() { return 0; }
    let Some(total_tris) = n_boxes.checked_mul(12) else { return 0; };
    let Some(tri_bytes) = total_tris.checked_mul(50) else { return 0; };
    let Some(total_bytes) = tri_bytes.checked_add(84) else { return 0; };
    if out_capacity < total_bytes { return 0; }
    let Some(n_floats) = n_boxes.checked_mul(6) else { return 0; };
    let b = unsafe { std::slice::from_raw_parts(boxes, n_floats) };
    for i in 0..n_boxes { let (x0, y0, z0, x1, y1, z1) = (b[i*6], b[i*6+1], b[i*6+2], b[i*6+3], b[i*6+4], b[i*6+5]); if !(x0.is_finite() && y0.is_finite() && z0.is_finite() && x1.is_finite() && y1.is_finite() && z1.is_finite()) || x0 > x1 || y0 > y1 || z0 > z1 { return 0; } }
    let out = unsafe { std::slice::from_raw_parts_mut(out_buf, total_bytes) };
    out[..80].fill(0); out[..24].copy_from_slice(b"SIMMRA_RUST_BARE_STL_V1 "); out[80..84].copy_from_slice(&(total_tris as u32).to_le_bytes());
    let mut off = 84usize;
    let mut push_tri = |n: [f32; 3], v0: [f32; 3], v1: [f32; 3], v2: [f32; 3]| { for vec in [n, v0, v1, v2] { for c in vec { out[off..off+4].copy_from_slice(&c.to_le_bytes()); off += 4; } } out[off..off+2].fill(0); off += 2; };
    for i in 0..n_boxes { let (x0, y0, z0, x1, y1, z1) = (b[i*6], b[i*6+1], b[i*6+2], b[i*6+3], b[i*6+4], b[i*6+5]); for (n, v) in [([0.0,0.0,-1.0],[[x0,y0,z0],[x0,y1,z0],[x1,y1,z0],[x1,y0,z0]]),([0.0,0.0,1.0],[[x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]]),([0.0,-1.0,0.0],[[x0,y0,z0],[x1,y0,z0],[x1,y0,z1],[x0,y0,z1]]),([0.0,1.0,0.0],[[x0,y1,z0],[x0,y1,z1],[x1,y1,z1],[x1,y1,z0]]),([-1.0,0.0,0.0],[[x0,y0,z0],[x0,y0,z1],[x0,y1,z1],[x0,y1,z0]]),([1.0,0.0,0.0],[[x1,y0,z0],[x1,y1,z0],[x1,y1,z1],[x1,y0,z1]])] { push_tri(n, v[0], v[1], v[2]); push_tri(n, v[0], v[2], v[3]); } }
    total_bytes
}
