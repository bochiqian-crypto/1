from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_prominences, stft


# -------------------- utils --------------------
def normalize01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mn, mx = float(np.min(x)), float(np.max(x))
    if mx <= mn:
        return np.zeros_like(x)
    return (x - mn) / (mx - mn)


def circ_diff(est: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return np.abs(((est - gt + 180.0) % 360.0) - 180.0)


def eval_metrics(gt: list[float], est: list[float]) -> dict:
    g = np.asarray(gt, dtype=np.float64)
    e = np.asarray(est, dtype=np.float64)
    err = circ_diff(e, g)
    return {
        "MAE": float(np.mean(err)),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "Acc@5": float(np.mean(err <= 5.0)),
        "GrossErr@20": float(np.mean(err > 20.0)),
    }


def stft_multich(audio_mn: np.ndarray, fs: int, nperseg: int, hop: int):
    noverlap = nperseg - hop
    Zm = []
    f = None
    for m in range(audio_mn.shape[0]):
        f, _, Z = stft(audio_mn[m], fs=fs, nperseg=nperseg, noverlap=noverlap, nfft=nperseg, boundary=None, padded=False)
        Zm.append(Z)
    return f, np.stack(Zm, axis=0)  # [M,F,T]


def all_pairs_and_dists(mic_xyz: np.ndarray):
    pairs, dists = [], []
    m = mic_xyz.shape[0]
    for i in range(m):
        for j in range(i + 1, m):
            pairs.append((i, j))
            dists.append(float(np.linalg.norm(mic_xyz[i] - mic_xyz[j])))
    return np.asarray(pairs, dtype=np.int32), np.asarray(dists, dtype=np.float64)


def balanced_pick(indices: np.ndarray, dists: np.ndarray, per_group: int) -> np.ndarray:
    if indices.size == 0:
        return indices
    ds = dists[indices]
    q1, q2 = np.quantile(ds, [1/3, 2/3])
    g1 = indices[ds <= q1]
    g2 = indices[(ds > q1) & (ds <= q2)]
    g3 = indices[ds > q2]

    def pick(x):
        if x.size <= per_group:
            return x
        step = max(1, x.size // per_group)
        return x[::step][:per_group]

    return np.unique(np.concatenate([pick(g1), pick(g2), pick(g3)]))


def build_subband_pair_sets(mic_xyz: np.ndarray, subbands: list[tuple[float, float]], c: float, eta: float, per_group: int):
    pairs, dists = all_pairs_and_dists(mic_xyz)
    pair_sets = {}
    stats = []
    for bi, (flo, fhi) in enumerate(subbands):
        dmax = eta * c / (2.0 * max(fhi, 1.0))
        valid = np.where(dists < dmax)[0]
        sel = balanced_pick(valid, dists, per_group)
        if sel.size == 0 and valid.size > 0:
            sel = valid[: min(valid.size, per_group)]
        pair_sets[bi] = pairs[sel]

        if sel.size > 0:
            sd = dists[sel]
            stats.append({
                "band": bi, "f_low": flo, "f_high": fhi, "pair_count": int(sel.size),
                "mean_baseline_m": float(np.mean(sd)), "max_baseline_m": float(np.max(sd)),
                "min_baseline_m": float(np.min(sd)), "dmax_m": float(dmax),
            })
        else:
            stats.append({
                "band": bi, "f_low": flo, "f_high": fhi, "pair_count": 0,
                "mean_baseline_m": np.nan, "max_baseline_m": np.nan, "min_baseline_m": np.nan,
                "dmax_m": float(dmax),
            })
    return pair_sets, pd.DataFrame(stats), int(pairs.shape[0])


def compute_coherence_msc(X: np.ndarray, pairs: np.ndarray, win_t: int = 1) -> np.ndarray:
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


def compute_rank1_ratio(X: np.ndarray, rep_channels: np.ndarray, win_t: int = 1) -> np.ndarray:
    Xs = X[rep_channels, :, :]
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


def make_beta(X: np.ndarray, beta_pairs: np.ndarray, beta_min: float, rep_ch: np.ndarray, variant: str) -> np.ndarray:
    act = normalize01(np.mean(np.abs(X) ** 2, axis=0))
    coh = compute_coherence_msc(X, beta_pairs, win_t=1)
    rk = compute_rank1_ratio(X, rep_ch, win_t=1)

    if variant == "beta1":
        b = np.ones_like(act)
    elif variant == "coherence":
        b = coh
    elif variant == "mean":
        b = (act + coh + rk) / 3.0
    else:
        raise ValueError(f"unknown beta variant: {variant}")
    return np.maximum(beta_min, normalize01(b) if variant != "beta1" else b)


# -------------------- cache --------------------
@dataclass
class CacheBundle:
    az_grid: np.ndarray
    freq_idx: np.ndarray
    freq_vals: np.ndarray
    pairs: np.ndarray
    tau_pair_az: np.ndarray          # [P,A]
    phase_pair_freq_az: np.ndarray   # [P,F,A]
    steering_freq_az_mic: np.ndarray # [F,A,M]


CACHE = {}


def cache_key(mic_xyz: np.ndarray, pairs: np.ndarray, az_grid: np.ndarray, freq_vals: np.ndarray, c: float, tag: str) -> str:
    return f"{tag}|m{mic_xyz.shape}|p{pairs.shape}|a{az_grid.size}|f{freq_vals.size}|c{c:.6f}|h{hash(mic_xyz.tobytes()) ^ hash(pairs.tobytes()) ^ hash(az_grid.tobytes()) ^ hash(freq_vals.tobytes())}"


def get_cache(mic_xyz: np.ndarray, pairs: np.ndarray, az_grid: np.ndarray, freqs: np.ndarray, freq_idx: np.ndarray, c: float, tag: str) -> CacheBundle:
    fvals = freqs[freq_idx]
    key = cache_key(mic_xyz, pairs, az_grid, fvals, c, tag)
    if key in CACHE:
        return CACHE[key]

    P, A = pairs.shape[0], az_grid.size
    F = fvals.size
    M = mic_xyz.shape[0]

    # tau cache
    tau = np.zeros((P, A), dtype=np.float64)
    for ai, az in enumerate(az_grid):
        u = np.array([math.cos(math.radians(float(az))), math.sin(math.radians(float(az))), 0.0], dtype=np.float64)
        d = mic_xyz[pairs[:, 0]] - mic_xyz[pairs[:, 1]]
        tau[:, ai] = -(d @ u) / c

    # phase cache
    phase = np.exp(-1j * 2.0 * np.pi * fvals[None, :, None] * tau[:, None, :])

    # steering cache
    steering = np.zeros((F, A, M), dtype=np.complex128)
    for ai, az in enumerate(az_grid):
        u = np.array([math.cos(math.radians(float(az))), math.sin(math.radians(float(az))), 0.0], dtype=np.float64)
        tau_m = -(mic_xyz @ u) / c
        steering[:, ai, :] = np.exp(-1j * 2.0 * np.pi * fvals[:, None] * tau_m[None, :])

    bundle = CacheBundle(az_grid=az_grid, freq_idx=freq_idx, freq_vals=fvals, pairs=pairs, tau_pair_az=tau, phase_pair_freq_az=phase, steering_freq_az_mic=steering)
    CACHE[key] = bundle
    return bundle


# -------------------- spectra --------------------
def s_dpw_cached(X: np.ndarray, freqs: np.ndarray, beta_ft: np.ndarray, cache: CacheBundle) -> np.ndarray:
    # X [M,F,T]
    idx = cache.freq_idx
    Xb = X[:, idx, :]
    b = beta_ft[idx, :]

    P = cache.pairs.shape[0]
    cps = np.zeros((P, idx.size, Xb.shape[2]), dtype=np.complex128)
    for p, (i, j) in enumerate(cache.pairs):
        cpx = Xb[i] * np.conj(Xb[j])
        cps[p] = cpx / (np.abs(cpx) + 1e-9)

    # ll[p,f,t,a] via broadcasting with cached phase[p,f,a]
    ll = np.real(cps[..., None] * np.conj(cache.phase_pair_freq_az[:, :, None, :]))
    s = np.sum(ll * b[None, :, :, None], axis=(0, 1, 2)) / (np.sum(b) * P + 1e-9)
    return normalize01(s)


def s_dpw_direct(X: np.ndarray, freqs: np.ndarray, beta_ft: np.ndarray, mic_xyz: np.ndarray, pairs: np.ndarray, az_grid: np.ndarray, c: float, idx: np.ndarray) -> np.ndarray:
    Xb = X[:, idx, :]
    b = beta_ft[idx, :]
    fvals = freqs[idx]
    P = pairs.shape[0]

    cps = np.zeros((P, idx.size, Xb.shape[2]), dtype=np.complex128)
    for p, (i, j) in enumerate(pairs):
        cpx = Xb[i] * np.conj(Xb[j])
        cps[p] = cpx / (np.abs(cpx) + 1e-9)

    out = np.zeros((az_grid.size,), dtype=np.float64)
    d = mic_xyz[pairs[:, 0]] - mic_xyz[pairs[:, 1]]
    for ai, az in enumerate(az_grid):
        u = np.array([math.cos(math.radians(float(az))), math.sin(math.radians(float(az))), 0.0], dtype=np.float64)
        tau = -(d @ u) / c
        phase = np.exp(-1j * 2.0 * np.pi * fvals[None, :, None] * tau[:, None, None])
        ll = np.real(cps * np.conj(phase))
        out[ai] = float(np.sum(ll * b[None, :, :]) / (np.sum(b) * P + 1e-9))
    return normalize01(out)


def dp_mvdr_music_cached(X: np.ndarray, beta_ft: np.ndarray, cache: CacheBundle, freq_decim_local: int = 1) -> tuple[np.ndarray, np.ndarray]:
    idx = cache.freq_idx[::max(1, freq_decim_local)]
    # map idx to local positions in cache arrays
    local = np.arange(cache.freq_idx.size)[::max(1, freq_decim_local)]

    Xb = X[:, idx, :]
    b = beta_ft[idx, :]
    M = Xb.shape[0]
    A = cache.az_grid.size

    pmvdr = np.zeros((A,), dtype=np.float64)
    pmusic = np.zeros((A,), dtype=np.float64)

    for k, fi in enumerate(local):
        Xf = Xb[:, k, :]
        w = b[k, :]
        R = np.einsum("t,mt,nt->mn", w, Xf, np.conj(Xf)) / (float(np.sum(w)) + 1e-9)
        dl = 1e-3 * (np.trace(R).real / M + 1e-9)
        R = R + dl * np.eye(M)
        Rinv = np.linalg.pinv(R)
        evals, evecs = np.linalg.eigh(R)
        En = evecs[:, : max(1, M - 1)]
        ProjN = En @ En.conj().T

        Afa = cache.steering_freq_az_mic[fi]  # [A,M]
        for ai in range(A):
            a = Afa[ai][:, None]
            pmvdr[ai] += 1.0 / max(float(np.real((a.conj().T @ Rinv @ a)[0, 0])), 1e-12)
            pmusic[ai] += 1.0 / max(float(np.real((a.conj().T @ ProjN @ a)[0, 0])), 1e-12)

    return normalize01(pmvdr), normalize01(pmusic)


def dp_mvdr_direct(X: np.ndarray, freqs: np.ndarray, beta_ft: np.ndarray, mic_xyz: np.ndarray, az_grid: np.ndarray, c: float, idx: np.ndarray) -> np.ndarray:
    Xb = X[:, idx, :]
    b = beta_ft[idx, :]
    fvals = freqs[idx]
    M = Xb.shape[0]
    out = np.zeros((az_grid.size,), dtype=np.float64)

    for fi, f in enumerate(fvals):
        Xf = Xb[:, fi, :]
        w = b[fi, :]
        R = np.einsum("t,mt,nt->mn", w, Xf, np.conj(Xf)) / (float(np.sum(w)) + 1e-9)
        dl = 1e-3 * (np.trace(R).real / M + 1e-9)
        R = R + dl * np.eye(M)
        Rinv = np.linalg.pinv(R)

        for ai, az in enumerate(az_grid):
            u = np.array([math.cos(math.radians(float(az))), math.sin(math.radians(float(az))), 0.0], dtype=np.float64)
            tau = -(mic_xyz @ u) / c
            a = np.exp(-1j * 2.0 * np.pi * f * tau)[:, None]
            out[ai] += 1.0 / max(float(np.real((a.conj().T @ Rinv @ a)[0, 0])), 1e-12)
    return normalize01(out)


def topk_from_spec(spec: np.ndarray, k: int, dist: int = 2) -> np.ndarray:
    p, _ = find_peaks(spec, distance=dist)
    if p.size == 0:
        return np.array([int(np.argmax(spec))], dtype=np.int32)
    ord_idx = np.argsort(spec[p])[::-1]
    return p[ord_idx][: min(k, p.size)]


def dedup_idxs(idxs: list[int], az_grid: np.ndarray, merge_deg: float = 3.0) -> list[int]:
    keep = []
    for idx in idxs:
        az = float(az_grid[idx])
        ok = True
        for j in keep:
            d = abs(((az - float(az_grid[j]) + 180.0) % 360.0) - 180.0)
            if d <= merge_deg:
                ok = False
                break
        if ok:
            keep.append(int(idx))
    return keep


def robust_residual_refine(X: np.ndarray, freqs: np.ndarray, beta_ft: np.ndarray, mic_xyz: np.ndarray, pairs: np.ndarray, center_az: float, c: float, fidx: np.ndarray, span: float, step: float, huber_delta: float = 0.7) -> float:
    az = np.arange(center_az - span, center_az + span + 1e-12, step, dtype=np.float64)
    az = ((az + 180.0) % 360.0) - 180.0

    Xb = X[:, fidx, :]
    b = beta_ft[fidx, :]
    fvals = freqs[fidx]

    P = pairs.shape[0]
    cps = np.zeros((P, fidx.size, Xb.shape[2]), dtype=np.complex128)
    for p, (i, j) in enumerate(pairs):
        cpx = Xb[i] * np.conj(Xb[j])
        cps[p] = cpx / (np.abs(cpx) + 1e-9)

    obs_phase = np.angle(cps)
    d = mic_xyz[pairs[:, 0]] - mic_xyz[pairs[:, 1]]

    best = (1e30, float(center_az))
    for a in az:
        u = np.array([math.cos(math.radians(float(a))), math.sin(math.radians(float(a))), 0.0], dtype=np.float64)
        tau = -(d @ u) / c
        pred = 2.0 * np.pi * fvals[None, :, None] * tau[:, None, None]
        res = np.angle(np.exp(1j * (obs_phase + pred)))
        ar = np.abs(res)
        hub = np.where(ar <= huber_delta, 0.5 * ar * ar, huber_delta * (ar - 0.5 * huber_delta))
        J = float(np.sum(hub * b[None, :, :])) / (np.sum(b) * P + 1e-9)
        if J < best[0]:
            best = (J, float(a))
    return best[1]


def infer_fs(ds: Path, cli_fs: int | None) -> int:
    if cli_fs is not None:
        return int(cli_fs)
    m = pd.read_csv(ds / "metadata.csv")
    for col in ["fs", "sample_rate", "sample_rate_hz"]:
        if col in m.columns:
            vals = pd.to_numeric(m[col], errors="coerce").dropna().unique()
            if vals.size:
                return int(vals[0])
    raise RuntimeError("Cannot infer fs; pass --fs")


def coarse_oracle(cands_deg: list[float], gt_deg: float) -> tuple[float, int, int, int]:
    if len(cands_deg) == 0:
        return 180.0, 0, 0, 0
    c = np.asarray(cands_deg, dtype=np.float64)
    e = circ_diff(c, np.full_like(c, gt_deg))
    b = float(np.min(e))
    return b, int(b <= 5), int(b <= 10), int(b <= 20)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default=r"D:/sim128_results/benchmark_rt60_sweep_v2_continuous")
    ap.add_argument("--out_metrics", type=str, default=r"D:/sim128_results/dpw_structopt_metrics.csv")
    ap.add_argument("--out_perf", type=str, default=r"D:/sim128_results/dpw_structopt_perf.csv")
    ap.add_argument("--out_gate", type=str, default=r"D:/sim128_results/dpw_structopt_gate.json")
    ap.add_argument("--out_coarse", type=str, default=r"D:/sim128_results/dpw_structopt_coarse_recall.csv")
    ap.add_argument("--out_pair", type=str, default=r"D:/sim128_results/dpw_structopt_pair_stats.csv")
    ap.add_argument("--fs", type=int, default=8000)
    ap.add_argument("--nperseg", type=int, default=256)
    ap.add_argument("--hop", type=int, default=256)
    ap.add_argument("--beta_variant", type=str, default="mean", choices=["beta1", "coherence", "mean"])
    ap.add_argument("--beta_min", type=float, default=0.05)
    ap.add_argument("--eta", type=float, default=0.8)
    ap.add_argument("--pair_per_group", type=int, default=24)
    ap.add_argument("--coarse_step", type=float, default=6.0)
    ap.add_argument("--fine_step", type=float, default=0.5)
    ap.add_argument("--fine_span", type=float, default=8.0)
    ap.add_argument("--k_coarse", type=int, default=12)
    ap.add_argument("--top3_refine", type=int, default=3)
    ap.add_argument("--freq_decim_coarse", type=int, default=8)
    ap.add_argument("--freq_decim_fine", type=int, default=2)
    ap.add_argument("--rt60_values", type=float, nargs="*", default=[0.6, 0.8, 1.0])
    args = ap.parse_args()

    ds = Path(args.data_dir)
    fs = infer_fs(ds, args.fs)

    meta = pd.read_csv(ds / "metadata.csv")
    mic_xyz = np.load(ds / "array_geometry.npy")
    if mic_xyz.shape == (3, 128):
        mic_xyz = mic_xyz.T
    if mic_xyz.shape != (128, 3):
        raise RuntimeError(f"mic_xyz must be [128,3], got {mic_xyz.shape}")

    subbands = [(200.0, 500.0), (500.0, 900.0), (900.0, 1400.0), (1400.0, 2000.0), (2000.0, 3000.0)]
    c_ref = float(meta["sound_speed"].iloc[0])
    pair_sets, pair_stats, total_pairs = build_subband_pair_sets(mic_xyz, subbands, c_ref, args.eta, args.pair_per_group)
    pair_stats.to_csv(args.out_pair, index=False)

    az_coarse = np.arange(-180.0, 180.0, args.coarse_step, dtype=np.float64)
    az_fine_global = np.arange(-180.0, 180.0, args.fine_step, dtype=np.float64)

    # debug gate: cache vs direct equivalence on one sample
    debug_row = meta[np.isclose(meta["rt60"].astype(float), 1.0)].iloc[0]
    sid = debug_row.sample_id
    feat = np.load(ds / "features" / f"{sid}.npz", allow_pickle=False)
    audio = np.load(ds / "raw_audio" / f"{sid}.npy")
    freqs, Xall = stft_multich(audio, fs=fs, nperseg=args.nperseg, hop=args.hop)
    valid = feat["valid_frame_mask"].astype(bool)
    gt_t = feat["gt_az_deg"].astype(np.float64)
    T = min(Xall.shape[2], valid.shape[0], gt_t.shape[0])
    v = np.where(valid[:T])[0]
    Xt = Xall[:, :, v]

    rep_idx = np.linspace(0, 127, 16, dtype=np.int32)
    beta_pairs = pair_sets[2] if pair_sets[2].shape[0] > 0 else pair_sets[0]
    beta = make_beta(Xt, beta_pairs, args.beta_min, rep_idx, args.beta_variant)

    # one band for strict equivalence check
    band_pairs = pair_sets[2] if pair_sets[2].shape[0] > 0 else pair_sets[0]
    fidx = np.where((freqs >= 900.0) & (freqs <= 1400.0))[0][::max(1, args.freq_decim_coarse)]
    cache = get_cache(mic_xyz, band_pairs, az_coarse, freqs, fidx, float(debug_row.sound_speed), tag="gate")

    s_cache = s_dpw_cached(Xt, freqs, beta, cache)
    s_direct = s_dpw_direct(Xt, freqs, beta, mic_xyz, band_pairs, az_coarse, float(debug_row.sound_speed), fidx)
    mv_cache, _ = dp_mvdr_music_cached(Xt, beta, cache, freq_decim_local=1)
    mv_direct = dp_mvdr_direct(Xt, freqs, beta, mic_xyz, az_coarse, float(debug_row.sound_speed), fidx)

    gate = {
        "s_argmax_same": int(np.argmax(s_cache)) == int(np.argmax(s_direct)),
        "mvdr_argmax_same": int(np.argmax(mv_cache)) == int(np.argmax(mv_direct)),
        "s_max_abs_diff": float(np.max(np.abs(s_cache - s_direct))),
        "mvdr_max_abs_diff": float(np.max(np.abs(mv_cache - mv_direct))),
        "threshold": 1e-5,
    }
    gate["pass"] = bool(gate["s_argmax_same"] and gate["mvdr_argmax_same"] and gate["s_max_abs_diff"] < 1e-5 and gate["mvdr_max_abs_diff"] < 1e-5)

    with open(args.out_gate, "w", encoding="utf-8") as f:
        json.dump(gate, f, indent=2, ensure_ascii=False)

    if not gate["pass"]:
        raise RuntimeError(f"Cache numerical equivalence failed: {gate}")

    # batch
    rt_set = {round(float(v), 6) for v in args.rt60_values}
    sub_meta = meta[meta["rt60"].round(6).isin(rt_set)].copy()

    coarse_rows = []
    metric_rows = []
    perf_rows = []

    for rt60, md in sub_meta.groupby("rt60"):
        gt_local = []
        est_s = []
        est_mv = []
        est_mu = []
        est_full_local = []
        est_full_robust = []

        t_start_rt = time.perf_counter()
        coarse_mae_list, r5, r10, r20 = [], [], [], []

        for _, r in md.iterrows():
            sid = r.sample_id
            feat = np.load(ds / "features" / f"{sid}.npz", allow_pickle=False)
            valid = feat["valid_frame_mask"].astype(bool)
            gt_t = feat["gt_az_deg"].astype(np.float64)
            audio = np.load(ds / "raw_audio" / f"{sid}.npy")
            freqs, Xall = stft_multich(audio, fs=fs, nperseg=args.nperseg, hop=args.hop)

            T = min(Xall.shape[2], valid.shape[0], gt_t.shape[0])
            v = np.where(valid[:T])[0]
            if v.size == 0:
                continue
            Xt = Xall[:, :, v]
            gt = float(np.median(gt_t[v]))
            c = float(r.sound_speed)

            rep_idx = np.linspace(0, 127, 16, dtype=np.int32)
            beta_pairs = pair_sets[2] if pair_sets[2].shape[0] > 0 else pair_sets[0]
            beta = make_beta(Xt, beta_pairs, args.beta_min, rep_idx, args.beta_variant)

            # coarse global search with caches by band
            s_coarse_bands = []
            mvdr_coarse_bands = []
            music_coarse_bands = []

            for bi, (blo, bhi) in enumerate(subbands):
                pairs = pair_sets[bi]
                if pairs.shape[0] == 0:
                    s_coarse_bands.append(np.zeros((az_coarse.size,), dtype=np.float64))
                    mvdr_coarse_bands.append(np.zeros((az_coarse.size,), dtype=np.float64))
                    music_coarse_bands.append(np.zeros((az_coarse.size,), dtype=np.float64))
                    continue
                fidx_b = np.where((freqs >= blo) & (freqs <= bhi))[0][::max(1, args.freq_decim_coarse)]
                if fidx_b.size == 0:
                    s_coarse_bands.append(np.zeros((az_coarse.size,), dtype=np.float64))
                    mvdr_coarse_bands.append(np.zeros((az_coarse.size,), dtype=np.float64))
                    music_coarse_bands.append(np.zeros((az_coarse.size,), dtype=np.float64))
                    continue
                cobj = get_cache(mic_xyz, pairs, az_coarse, freqs, fidx_b, c, tag=f"rt{rt60}_b{bi}_coarse")
                s_b = s_dpw_cached(Xt, freqs, beta, cobj)
                mv_b, mu_b = dp_mvdr_music_cached(Xt, beta, cobj, freq_decim_local=1)
                s_coarse_bands.append(s_b)
                mvdr_coarse_bands.append(mv_b)
                music_coarse_bands.append(mu_b)

            s_coarse = normalize01(np.mean(np.stack(s_coarse_bands, axis=0), axis=0))
            mvdr_coarse = normalize01(np.mean(np.stack(mvdr_coarse_bands, axis=0), axis=0))
            music_coarse = normalize01(np.mean(np.stack(music_coarse_bands, axis=0), axis=0))

            # coarse candidates and recall
            idxs = []
            idxs += topk_from_spec(s_coarse, args.k_coarse, dist=1).tolist()
            idxs += topk_from_spec(mvdr_coarse, args.k_coarse, dist=1).tolist()
            idxs += topk_from_spec(music_coarse, args.k_coarse, dist=1).tolist()
            idxs = dedup_idxs(idxs, az_coarse, merge_deg=3.0)
            cand_deg = [float(az_coarse[i]) for i in idxs]
            bmae, bb5, bb10, bb20 = coarse_oracle(cand_deg, gt)
            coarse_mae_list.append(bmae); r5.append(bb5); r10.append(bb10); r20.append(bb20)

            # ranking -> top3 refine windows
            prom_peaks, _ = find_peaks(s_coarse, distance=1)
            prom = np.zeros_like(s_coarse)
            if prom_peaks.size > 0:
                pr = peak_prominences(s_coarse, prom_peaks)[0]
                prom[prom_peaks] = normalize01(pr)

            s_n, m_n, p_n = normalize01(s_coarse), normalize01(mvdr_coarse), normalize01(prom)
            scores = []
            for i in idxs:
                scores.append((0.5 * m_n[i] + 0.3 * s_n[i] + 0.2 * p_n[i], i))
            scores.sort(key=lambda x: x[0], reverse=True)
            top_idxs = [i for _, i in scores[: min(args.top3_refine, len(scores))]]
            if not top_idxs:
                top_idxs = [int(np.argmax(s_coarse))]

            # local high-res only around top3
            local_candidates = []
            robust_candidates = []
            for idx0 in top_idxs:
                c0 = float(az_coarse[idx0])
                az_local = np.arange(c0 - args.fine_span, c0 + args.fine_span + 1e-12, args.fine_step, dtype=np.float64)
                az_local = ((az_local + 180.0) % 360.0) - 180.0

                # local spectrum from middle-band cache/direct (fast enough small window)
                pairs_mid = pair_sets[2] if pair_sets[2].shape[0] > 0 else pair_sets[0]
                fidx_mid = np.where((freqs >= 900.0) & (freqs <= 1400.0))[0][::max(1, args.freq_decim_fine)]
                cache_local = get_cache(mic_xyz, pairs_mid, az_local, freqs, fidx_mid, c, tag=f"local_{rt60}_{sid}_{idx0}")
                s_local = s_dpw_cached(Xt, freqs, beta, cache_local)
                local_candidates.append(float(az_local[int(np.argmax(s_local))]))

                robust_candidates.append(robust_residual_refine(Xt, freqs, beta, mic_xyz, pairs_mid, c0, c, fidx_mid, span=args.fine_span, step=args.fine_step, huber_delta=0.7))

            # aggregate top3 by best coarse score mapped to refined candidate
            est_local = local_candidates[0]
            est_robust = robust_candidates[0]

            gt_local.append(gt)
            est_s.append(float(az_coarse[int(np.argmax(s_coarse))]))
            est_mv.append(float(az_coarse[int(np.argmax(mvdr_coarse))]))
            est_mu.append(float(az_coarse[int(np.argmax(music_coarse))]))
            est_full_local.append(est_local)
            est_full_robust.append(est_robust)

        t_end_rt = time.perf_counter()

        if len(gt_local) == 0:
            continue

        coarse_rows.append({
            "rt60": float(rt60),
            "coarse_oracle_MAE": float(np.mean(coarse_mae_list)),
            "Recall@5": float(np.mean(r5)),
            "Recall@10": float(np.mean(r10)),
            "Recall@20": float(np.mean(r20)),
        })

        metric_rows.append({"rt60": float(rt60), "method": "S_DPW", **eval_metrics(gt_local, est_s)})
        metric_rows.append({"rt60": float(rt60), "method": "DP_MVDR", **eval_metrics(gt_local, est_mv)})
        metric_rows.append({"rt60": float(rt60), "method": "DP_MUSIC", **eval_metrics(gt_local, est_mu)})
        metric_rows.append({"rt60": float(rt60), "method": "DPW_full_local_refine", **eval_metrics(gt_local, est_full_local)})
        metric_rows.append({"rt60": float(rt60), "method": "DPW_full_robust_refine", **eval_metrics(gt_local, est_full_robust)})

        perf_rows.append({
            "rt60": float(rt60),
            "num_samples": int(len(gt_local)),
            "elapsed_sec": float(t_end_rt - t_start_rt),
            "sec_per_sample": float((t_end_rt - t_start_rt) / max(1, len(gt_local))),
            "coarse_step_deg": float(args.coarse_step),
            "fine_step_deg": float(args.fine_step),
            "top3_refine": int(args.top3_refine),
        })

    mdf = pd.DataFrame(metric_rows).sort_values(["rt60", "method"])
    cdf = pd.DataFrame(coarse_rows).sort_values(["rt60"])
    pdf = pd.DataFrame(perf_rows).sort_values(["rt60"])

    mdf.to_csv(args.out_metrics, index=False)
    cdf.to_csv(args.out_coarse, index=False)
    pdf.to_csv(args.out_perf, index=False)

    print(args.out_metrics)
    print(mdf.to_string(index=False))
    print(args.out_coarse)
    print(cdf.to_string(index=False))
    print(args.out_perf)
    print(pdf.to_string(index=False))
    print(args.out_pair)
    print(args.out_gate)


if __name__ == "__main__":
    main()
