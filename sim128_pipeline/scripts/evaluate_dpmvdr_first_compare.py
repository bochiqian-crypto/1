from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_prominences, stft


def normalize01(x):
    x = np.asarray(x, dtype=np.float64)
    mn, mx = float(np.min(x)), float(np.max(x))
    if mx <= mn:
        return np.zeros_like(x)
    return (x - mn) / (mx - mn)


def circ_diff(est, gt):
    return np.abs(((est - gt + 180.0) % 360.0) - 180.0)


def eval_metrics(gt, est):
    g = np.asarray(gt, dtype=np.float64)
    e = np.asarray(est, dtype=np.float64)
    err = circ_diff(e, g)
    return {
        "MAE": float(np.mean(err)),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "Acc@5": float(np.mean(err <= 5.0)),
        "GrossErr@20": float(np.mean(err > 20.0)),
    }


def stft_multich(audio_mn, fs, nperseg=256, hop=256):
    noverlap = nperseg - hop
    Zm = []
    f = None
    for m in range(audio_mn.shape[0]):
        f, _, Z = stft(audio_mn[m], fs=fs, nperseg=nperseg, noverlap=noverlap, nfft=nperseg, boundary=None, padded=False)
        Zm.append(Z)
    return f, np.stack(Zm, axis=0)


def all_pairs_and_dists(mic_xyz):
    pairs, dists = [], []
    m = mic_xyz.shape[0]
    for i in range(m):
        for j in range(i + 1, m):
            pairs.append((i, j))
            dists.append(float(np.linalg.norm(mic_xyz[i] - mic_xyz[j])))
    return np.asarray(pairs, dtype=np.int32), np.asarray(dists, dtype=np.float64)


def balanced_pick(indices, dists, per_group):
    if indices.size == 0:
        return indices
    ds = dists[indices]
    q1, q2 = np.quantile(ds, [1 / 3, 2 / 3])
    g1 = indices[ds <= q1]
    g2 = indices[(ds > q1) & (ds <= q2)]
    g3 = indices[ds > q2]

    def pick(x):
        if x.size <= per_group:
            return x
        step = max(1, x.size // per_group)
        return x[::step][:per_group]

    return np.unique(np.concatenate([pick(g1), pick(g2), pick(g3)]))


def build_subband_pair_sets(mic_xyz, subbands, c, eta=0.8, per_group=24):
    pairs, dists = all_pairs_and_dists(mic_xyz)
    pair_sets = {}
    for bi, (_, fhi) in enumerate(subbands):
        dmax = eta * c / (2.0 * max(fhi, 1.0))
        valid = np.where(dists < dmax)[0]
        sel = balanced_pick(valid, dists, per_group)
        if sel.size == 0 and valid.size > 0:
            sel = valid[: min(valid.size, per_group)]
        pair_sets[bi] = pairs[sel]
    return pair_sets


def compute_coherence_msc(X, pairs, win_t=1):
    _, F, T = X.shape
    out = np.zeros((F, T), dtype=np.float64)
    if pairs.shape[0] == 0:
        return out
    for t in range(T):
        t0, t1 = max(0, t - win_t), min(T, t + win_t + 1)
        Xw = X[:, :, t0:t1]
        acc = np.zeros((F,), dtype=np.float64)
        for (i, j) in pairs:
            Xi = Xw[i]
            Xj = Xw[j]
            num = np.abs(np.sum(Xi * np.conj(Xj), axis=1))
            den = np.sqrt(np.sum(np.abs(Xi) ** 2, axis=1) * np.sum(np.abs(Xj) ** 2, axis=1)) + 1e-9
            acc += num / den
        out[:, t] = acc / pairs.shape[0]
    return normalize01(out)


def compute_rank1_ratio(X, rep_idx, win_t=1):
    Xs = X[rep_idx]
    _, F, T = Xs.shape
    out = np.zeros((F, T), dtype=np.float64)
    for t in range(T):
        t0, t1 = max(0, t - win_t), min(T, t + win_t + 1)
        for f in range(F):
            A = Xs[:, f, t0:t1]
            R = (A @ A.conj().T) / max(1, A.shape[1])
            lam = np.sort(np.real(np.linalg.eigvalsh(R)))[::-1]
            out[f, t] = float(lam[0] / (np.sum(lam) + 1e-9))
    return normalize01(out)


def make_beta_mean(X, beta_pairs, beta_min=0.05):
    rep_idx = np.linspace(0, X.shape[0] - 1, 16, dtype=np.int32)
    act = normalize01(np.mean(np.abs(X) ** 2, axis=0))
    coh = compute_coherence_msc(X, beta_pairs, win_t=1)
    rk = compute_rank1_ratio(X, rep_idx, win_t=1)
    b = normalize01((act + coh + rk) / 3.0)
    return np.maximum(beta_min, b)


def s_dpw_band(X, freqs, az_grid, mic_xyz, pairs, beta, flo, fhi, c):
    if pairs.shape[0] == 0:
        return np.zeros((az_grid.size,), dtype=np.float64)
    mk = (freqs >= flo) & (freqs <= fhi)
    if np.count_nonzero(mk) == 0:
        return np.zeros((az_grid.size,), dtype=np.float64)
    f = freqs[mk]
    Xb = X[:, mk, :]
    b = beta[mk, :]

    cps = np.zeros((pairs.shape[0], Xb.shape[1], Xb.shape[2]), dtype=np.complex128)
    for p, (i, j) in enumerate(pairs):
        cpx = Xb[i] * np.conj(Xb[j])
        cps[p] = cpx / (np.abs(cpx) + 1e-9)

    d = mic_xyz[pairs[:, 0]] - mic_xyz[pairs[:, 1]]
    out = np.zeros((az_grid.size,), dtype=np.float64)
    for ai, az in enumerate(az_grid):
        u = np.array([math.cos(math.radians(float(az))), math.sin(math.radians(float(az))), 0.0], dtype=np.float64)
        tau = -(d @ u) / c
        phase = np.exp(-1j * 2.0 * np.pi * f[None, :, None] * tau[:, None, None])
        ll = np.real(cps * np.conj(phase))
        out[ai] = float(np.sum(ll * b[None, :, :]) / (np.sum(b) * pairs.shape[0] + 1e-9))
    return normalize01(out)


def dp_mvdr_music(X, freqs, az_grid, mic_xyz, beta, flo, fhi, c, freq_decim=8):
    mk = (freqs >= flo) & (freqs <= fhi)
    if np.count_nonzero(mk) < 2:
        mk = freqs > 0
    f = freqs[mk][::max(1, freq_decim)]
    Xb = X[:, mk, :][:, ::max(1, freq_decim), :]
    b = beta[mk, :][::max(1, freq_decim), :]

    M = Xb.shape[0]
    pmvdr = np.zeros((az_grid.size,), dtype=np.float64)
    pmusic = np.zeros((az_grid.size,), dtype=np.float64)
    for fi, fv in enumerate(f):
        Xf = Xb[:, fi, :]
        w = b[fi, :]
        R = np.einsum("t,mt,nt->mn", w, Xf, np.conj(Xf)) / (float(np.sum(w)) + 1e-9)
        dl = 1e-3 * (np.trace(R).real / M + 1e-9)
        R = R + dl * np.eye(M)
        Rinv = np.linalg.pinv(R)
        evals, evecs = np.linalg.eigh(R)
        En = evecs[:, : max(1, M - 1)]
        ProjN = En @ En.conj().T

        for ai, az in enumerate(az_grid):
            u = np.array([math.cos(math.radians(float(az))), math.sin(math.radians(float(az))), 0.0], dtype=np.float64)
            tau = -(mic_xyz @ u) / c
            a = np.exp(-1j * 2.0 * np.pi * fv * tau)[:, None]
            pmvdr[ai] += 1.0 / max(float(np.real((a.conj().T @ Rinv @ a)[0, 0])), 1e-12)
            pmusic[ai] += 1.0 / max(float(np.real((a.conj().T @ ProjN @ a)[0, 0])), 1e-12)

    return normalize01(pmvdr), normalize01(pmusic)


def topk_from_spec(spec, k=12, dist=2):
    p, _ = find_peaks(spec, distance=dist)
    if p.size == 0:
        return np.array([int(np.argmax(spec))], dtype=np.int32)
    ord_idx = np.argsort(spec[p])[::-1]
    return p[ord_idx][: min(k, p.size)]


def dedup_idxs(idxs, az_grid, merge_deg=3.0):
    keep = []
    for idx in idxs:
        a = float(az_grid[idx])
        ok = True
        for j in keep:
            d = abs(((a - float(az_grid[j]) + 180.0) % 360.0) - 180.0)
            if d <= merge_deg:
                ok = False
                break
        if ok:
            keep.append(int(idx))
    return keep


def support_count_for_candidate(idx, sb_specs, az_grid, tol_deg=3.0):
    az = float(az_grid[idx])
    c = 0
    for s in sb_specs:
        i = int(np.argmax(s))
        d = abs(((az - float(az_grid[i]) + 180.0) % 360.0) - 180.0)
        if d <= tol_deg:
            c += 1
    return c


def infer_fs(ds, cli_fs):
    if cli_fs is not None:
        return int(cli_fs)
    m = pd.read_csv(ds / "metadata.csv")
    for col in ["fs", "sample_rate", "sample_rate_hz"]:
        if col in m.columns:
            vals = pd.to_numeric(m[col], errors="coerce").dropna().unique()
            if vals.size:
                return int(vals[0])
    raise RuntimeError("Cannot infer fs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default=r"D:/sim128_results/benchmark_rt60_sweep_v2_continuous")
    ap.add_argument("--out_csv", type=str, default=r"D:/sim128_results/dpw_dpmvdr_first_compare.csv")
    ap.add_argument("--fs", type=int, default=8000)
    ap.add_argument("--coarse_step", type=float, default=6.0)
    ap.add_argument("--k_coarse", type=int, default=12)
    ap.add_argument("--freq_decim", type=int, default=8)
    ap.add_argument("--switch_disagree_deg", type=float, default=12.0)
    ap.add_argument("--switch_support_min", type=int, default=3)
    ap.add_argument("--switch_margin", type=float, default=0.08)
    ap.add_argument("--rt60_values", type=float, nargs="*", default=[0.6, 0.8, 1.0])
    args = ap.parse_args()

    ds = Path(args.data_dir)
    fs = infer_fs(ds, args.fs)
    meta = pd.read_csv(ds / "metadata.csv")
    mic = np.load(ds / "array_geometry.npy")
    if mic.shape == (3, 128):
        mic = mic.T

    subbands = [(200.0, 500.0), (500.0, 900.0), (900.0, 1400.0), (1400.0, 2000.0), (2000.0, 3000.0)]
    c_ref = float(meta["sound_speed"].iloc[0])
    pair_sets = build_subband_pair_sets(mic, subbands, c_ref, eta=0.8, per_group=24)

    az_coarse = np.arange(-180.0, 180.0, args.coarse_step, dtype=np.float64)

    rows = []
    for rt60, md in meta[meta["rt60"].round(6).isin({round(v,6) for v in args.rt60_values})].groupby("rt60"):
        gt_all = []
        est_mvdr = []
        est_full = []
        est_mvdr_first = []
        oracle_err = []
        r5 = []; r10=[]; r20=[]

        for _, r in md.iterrows():
            feat = np.load(ds / "features" / f"{r.sample_id}.npz", allow_pickle=False)
            audio = np.load(ds / "raw_audio" / f"{r.sample_id}.npy")
            freqs, Xall = stft_multich(audio, fs=fs)
            valid = feat["valid_frame_mask"].astype(bool)
            gt_t = feat["gt_az_deg"].astype(np.float64)
            T = min(Xall.shape[2], valid.shape[0], gt_t.shape[0])
            v = np.where(valid[:T])[0]
            if v.size == 0:
                continue
            X = Xall[:, :, v]
            gt = float(np.median(gt_t[v]))
            c = float(r.sound_speed)

            beta_pairs = pair_sets[2] if pair_sets[2].shape[0] > 0 else pair_sets[0]
            beta = make_beta_mean(X, beta_pairs, beta_min=0.05)

            s_bands = []
            mv_bands = []
            mu_bands = []
            for bi, (lo, hi) in enumerate(subbands):
                s_bands.append(s_dpw_band(X, freqs, az_coarse, mic, pair_sets[bi], beta, lo, hi, c))
                mv, mu = dp_mvdr_music(X, freqs, az_coarse, mic, beta, lo, hi, c, freq_decim=args.freq_decim)
                mv_bands.append(mv)
                mu_bands.append(mu)

            s = normalize01(np.mean(np.stack(s_bands), axis=0))
            mv = normalize01(np.mean(np.stack(mv_bands), axis=0))
            mu = normalize01(np.mean(np.stack(mu_bands), axis=0))

            idxs = []
            idxs += topk_from_spec(s, args.k_coarse, dist=1).tolist()
            idxs += topk_from_spec(mv, args.k_coarse, dist=1).tolist()
            idxs += topk_from_spec(mu, args.k_coarse, dist=1).tolist()
            idxs = dedup_idxs(idxs, az_coarse, merge_deg=3.0)
            if not idxs:
                idxs = [int(np.argmax(mv))]

            cand_deg = np.array([float(az_coarse[i]) for i in idxs], dtype=np.float64)
            err = circ_diff(cand_deg, np.full_like(cand_deg, gt))
            best = float(np.min(err))
            oracle_err.append(best); r5.append(best<=5); r10.append(best<=10); r20.append(best<=20)

            prom_peaks, _ = find_peaks(s, distance=1)
            prom = np.zeros_like(s)
            if prom_peaks.size > 0:
                pr = peak_prominences(s, prom_peaks)[0]
                prom[prom_peaks] = normalize01(pr)

            s_n = normalize01(s); m_n = normalize01(mv); p_n = normalize01(prom)
            scores = [(0.5*m_n[i] + 0.3*s_n[i] + 0.2*p_n[i], i) for i in idxs]
            scores.sort(key=lambda x: x[0], reverse=True)
            i_full = int(scores[0][1])

            i_mv = int(np.argmax(mv))
            az_mv = float(az_coarse[i_mv])
            az_full = float(az_coarse[i_full])

            support = support_count_for_candidate(i_full, s_bands, az_coarse, tol_deg=3.0)
            margin = float(scores[0][0] - (scores[1][0] if len(scores) > 1 else 0.0))
            disagree = float(abs(((az_full - az_mv + 180.0) % 360.0) - 180.0))

            use_full = (disagree >= args.switch_disagree_deg) and (support >= args.switch_support_min) and (margin >= args.switch_margin)
            az_mvdr_first = az_full if use_full else az_mv

            gt_all.append(gt)
            est_mvdr.append(az_mv)
            est_full.append(az_full)
            est_mvdr_first.append(az_mvdr_first)

        rows.append({"rt60": float(rt60), "method": "DP-MVDR", **eval_metrics(gt_all, est_mvdr)})
        rows.append({"rt60": float(rt60), "method": "DPW-full current", **eval_metrics(gt_all, est_full)})
        rows.append({"rt60": float(rt60), "method": "DP-MVDR-first full", **eval_metrics(gt_all, est_mvdr_first)})
        rows.append({
            "rt60": float(rt60), "method": "oracle coarse",
            "MAE": float(np.mean(oracle_err)), "RMSE": 0.0,
            "Acc@5": float(np.mean(r5)), "GrossErr@20": float(1.0 - np.mean(r20))
        })

    out = pd.DataFrame(rows).sort_values(["rt60", "method"])
    out.to_csv(args.out_csv, index=False)
    print(args.out_csv)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
