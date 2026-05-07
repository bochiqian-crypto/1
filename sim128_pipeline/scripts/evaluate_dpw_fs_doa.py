from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_prominences, stft


def circ_diff(est: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return np.abs(((est - gt + 180.0) % 360.0) - 180.0)


def normalize01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx <= mn:
        return np.zeros_like(x)
    return (x - mn) / (mx - mn)


def safe_norm(v: np.ndarray, axis=None, eps: float = 1e-9) -> np.ndarray:
    return np.sqrt(np.sum(np.abs(v) ** 2, axis=axis) + eps)


def hp_pick(pm: np.ndarray, pv: np.ndarray, az_grid: np.ndarray) -> float:
    avg = normalize01(0.5 * pm + 0.5 * pv)
    pk, _ = find_peaks(avg, distance=4)
    if pk.size == 0:
        return float(az_grid[int(np.argmax(avg))])
    prom = peak_prominences(avg, pk)[0]
    score = avg[pk] + normalize01(prom)
    return float(az_grid[int(pk[int(np.argmax(score))])])


def build_balanced_pairs(mic_xyz: np.ndarray, target_per_group: int = 24) -> tuple[np.ndarray, np.ndarray]:
    m = mic_xyz.shape[0]
    pairs = []
    dists = []
    for i in range(m):
        for j in range(i + 1, m):
            d = float(np.linalg.norm(mic_xyz[i] - mic_xyz[j]))
            pairs.append((i, j))
            dists.append(d)
    pairs = np.asarray(pairs, dtype=np.int32)
    dists = np.asarray(dists, dtype=np.float64)

    q1, q2 = np.quantile(dists, [1 / 3, 2 / 3])
    idx_short = np.where(dists <= q1)[0]
    idx_mid = np.where((dists > q1) & (dists <= q2))[0]
    idx_long = np.where(dists > q2)[0]

    def pick(idx: np.ndarray) -> np.ndarray:
        if idx.size <= target_per_group:
            return idx
        step = max(1, idx.size // target_per_group)
        return idx[::step][:target_per_group]

    sel = np.concatenate([pick(idx_short), pick(idx_mid), pick(idx_long)])
    sel = np.unique(sel)
    return pairs[sel], dists[sel]


def stft_multich(audio_mn: np.ndarray, fs: int, nperseg: int = 256, hop: int = 256):
    # audio_mn: [M, N]
    noverlap = nperseg - hop
    Zm = []
    f = None
    for m in range(audio_mn.shape[0]):
        f, _, Z = stft(audio_mn[m], fs=fs, nperseg=nperseg, noverlap=noverlap, nfft=nperseg, boundary=None, padded=False)
        Zm.append(Z)
    X = np.stack(Zm, axis=0)  # [M,F,T]
    return f, X


def compute_beta(X_mft: np.ndarray, pairs: np.ndarray, beta_min: float = 0.05) -> dict[str, np.ndarray]:
    # X_mft [M,F,T]
    M, F, T = X_mft.shape

    # activity per (f,t)
    e = np.mean(np.abs(X_mft) ** 2, axis=0)  # [F,T]
    e_n = normalize01(e)

    # rank1 salience proxy (fast): normalized channel concentration at (f,t)
    p = np.abs(X_mft) ** 2  # [M,F,T]
    p_sum = np.sum(p, axis=0) + 1e-9  # [F,T]
    p_max = np.max(p, axis=0)
    d_n = normalize01(p_max / p_sum)

    # pair coherence proxy per (f,t)
    g = np.zeros((F, T), dtype=np.float64)
    for (i, j) in pairs:
        xi = X_mft[i]
        xj = X_mft[j]
        cps = xi * np.conj(xj)
        cps /= (np.abs(cps) + 1e-9)
        g += np.abs(cps)
    g /= max(1, pairs.shape[0])
    g_n = normalize01(g)

    full = np.maximum(beta_min, d_n * g_n * e_n)
    activity = np.maximum(beta_min, e_n)
    coherence = np.maximum(beta_min, g_n)
    rank1 = np.maximum(beta_min, d_n)
    ones = np.ones_like(full)

    return {
        "beta1": ones,
        "activity": activity,
        "coherence": coherence,
        "rank1": rank1,
        "full": full,
        "components": {"activity": e_n, "coherence": g_n, "rank1": d_n},
    }


def steering_tau_pairs(mic_xyz: np.ndarray, pairs: np.ndarray, az_deg: float, c: float) -> np.ndarray:
    u = np.array([math.cos(math.radians(az_deg)), math.sin(math.radians(az_deg)), 0.0], dtype=np.float64)
    out = np.zeros((pairs.shape[0],), dtype=np.float64)
    for k, (i, j) in enumerate(pairs):
        out[k] = -float(np.dot(mic_xyz[i] - mic_xyz[j], u)) / c
    return out


def s_dpw_spectrum(X_mft: np.ndarray, freqs: np.ndarray, az_grid: np.ndarray, mic_xyz: np.ndarray, pairs: np.ndarray, beta_ft: np.ndarray, f_low: float, f_high: float, c: float) -> np.ndarray:
    # beta_ft [F,T]
    mk = (freqs >= f_low) & (freqs <= f_high)
    fsel = freqs[mk]
    if fsel.size == 0:
        mk = freqs > 0
        fsel = freqs[mk]

    X = X_mft[:, mk, :]  # [M,F,T]
    F = X.shape[1]
    T = X.shape[2]
    cps = np.zeros((pairs.shape[0], F, T), dtype=np.complex128)
    for p, (i, j) in enumerate(pairs):
        cpx = X[i] * np.conj(X[j])
        cps[p] = cpx / (np.abs(cpx) + 1e-9)

    b = beta_ft[mk, :]  # [F,T]
    S = np.zeros((az_grid.size,), dtype=np.float64)
    for ai, az in enumerate(az_grid):
        tau = steering_tau_pairs(mic_xyz, pairs, float(az), c)[:, None, None]  # [P,1,1]
        pred = np.exp(-1j * 2.0 * np.pi * fsel[None, :, None] * tau)
        # cosine consistency
        ll = np.real(cps * np.conj(pred))
        s = np.sum(ll * b[None, :, :]) / (np.sum(b) * pairs.shape[0] + 1e-9)
        S[ai] = float(s)
    return normalize01(S)


def dp_cov_spectra(X_mft: np.ndarray, freqs: np.ndarray, az_grid: np.ndarray, mic_xyz: np.ndarray, beta_ft: np.ndarray, f_low: float, f_high: float, c: float, freq_decim: int = 2) -> tuple[np.ndarray, np.ndarray]:
    mk = (freqs >= f_low) & (freqs <= f_high)
    if np.count_nonzero(mk) < 2:
        mk = freqs > 0
    fsel = freqs[mk][::max(1, freq_decim)]
    X = X_mft[:, mk, :][:, ::max(1, freq_decim), :]  # [M,F,T]
    b = beta_ft[mk, :][::max(1, freq_decim), :]   # [F,T]

    M = X.shape[0]
    P_mvdr = np.zeros((az_grid.size,), dtype=np.float64)
    P_music = np.zeros((az_grid.size,), dtype=np.float64)

    # precompute steering per freq and az
    A = np.zeros((fsel.size, az_grid.size, M), dtype=np.complex128)
    for fi, f in enumerate(fsel):
        for ai, az in enumerate(az_grid):
            u = np.array([math.cos(math.radians(float(az))), math.sin(math.radians(float(az))), 0.0], dtype=np.float64)
            tau = -(mic_xyz @ u) / c
            A[fi, ai, :] = np.exp(-1j * 2.0 * np.pi * f * tau)

    for fi in range(fsel.size):
        Xf = X[:, fi, :]  # [M,T]
        w = b[fi, :]
        den = float(np.sum(w)) + 1e-9
        R = np.einsum("t,mt,nt->mn", w, Xf, np.conj(Xf)) / den
        dl = 1e-3 * (np.trace(R).real / M + 1e-9)
        R = R + dl * np.eye(M)
        try:
            Rinv = np.linalg.inv(R)
        except np.linalg.LinAlgError:
            Rinv = np.linalg.pinv(R)

        evals, evecs = np.linalg.eigh(R)
        n_sig = 1
        En = evecs[:, : max(1, M - n_sig)]
        ProjN = En @ En.conj().T

        for ai in range(az_grid.size):
            a = A[fi, ai, :][:, None]
            den_mvdr = np.real((a.conj().T @ Rinv @ a)[0, 0])
            den_mvdr = max(den_mvdr, 1e-12)
            P_mvdr[ai] += 1.0 / den_mvdr

            den_music = np.real((a.conj().T @ ProjN @ a)[0, 0])
            den_music = max(den_music, 1e-12)
            P_music[ai] += 1.0 / den_music

    return normalize01(P_mvdr), normalize01(P_music)


def topk_from_spec(spec: np.ndarray, k: int, dist: int = 4) -> np.ndarray:
    peaks, _ = find_peaks(spec, distance=dist)
    if peaks.size == 0:
        return np.array([int(np.argmax(spec))], dtype=np.int32)
    order = np.argsort(spec[peaks])[::-1]
    return peaks[order][: min(k, peaks.size)]


def dedup_idxs(idxs: list[int], az_grid: np.ndarray, merge_deg: float = 3.0) -> list[int]:
    keep = []
    for idx in idxs:
        a = float(az_grid[idx])
        ok = True
        for j in keep:
            b = float(az_grid[j])
            d = abs(((a - b + 180.0) % 360.0) - 180.0)
            if d <= merge_deg:
                ok = False
                break
        if ok:
            keep.append(int(idx))
    return keep


def local_refine(center_az: float, X_mft: np.ndarray, freqs: np.ndarray, mic_xyz: np.ndarray, pairs: np.ndarray, beta_ft: np.ndarray, f_low: float, f_high: float, c: float, span: float = 4.0, step: float = 0.5) -> float:
    grid = np.arange(center_az - span, center_az + span + 1e-6, step, dtype=np.float64)
    # wrap to [-180,180)
    grid = ((grid + 180.0) % 360.0) - 180.0
    s = s_dpw_spectrum(X_mft, freqs, grid, mic_xyz, pairs, beta_ft, f_low, f_high, c)
    return float(grid[int(np.argmax(s))])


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default=r"D:/sim128_results/benchmark_rt60_sweep_v2_continuous")
    ap.add_argument("--out_csv", type=str, default=r"D:/sim128_results/dpw_fs_doa_cont_rt60_metrics.csv")
    ap.add_argument("--out_beta_csv", type=str, default=r"D:/sim128_results/dpw_beta_ablation_cont_rt60.csv")
    ap.add_argument("--out_pair_csv", type=str, default=r"D:/sim128_results/dpw_pair_stats.csv")
    ap.add_argument("--fs", type=int, default=8000)
    ap.add_argument("--nperseg", type=int, default=256)
    ap.add_argument("--hop", type=int, default=256)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--beta_min", type=float, default=0.05)
    ap.add_argument("--rt60_values", type=float, nargs="*", default=[0.6, 0.8, 1.0])
    ap.add_argument("--pair_per_group", type=int, default=24)
    ap.add_argument("--freq_decim", type=int, default=2)
    ap.add_argument("--az_step", type=int, default=6)
    ap.add_argument("--max_samples", type=int, default=0)
    args = ap.parse_args()

    ds = Path(args.data_dir)
    meta = pd.read_csv(ds / "metadata.csv")
    mic_xyz = np.load(ds / "array_geometry.npy")

    pairs, dists = build_balanced_pairs(mic_xyz, target_per_group=args.pair_per_group)

    pair_stats = pd.DataFrame([
        {
            "pair_count": int(pairs.shape[0]),
            "mean_baseline_m": float(np.mean(dists)),
            "max_baseline_m": float(np.max(dists)),
            "min_baseline_m": float(np.min(dists)),
        }
    ])
    pair_stats.to_csv(args.out_pair_csv, index=False)

    method_names = [
        "mvdr_top1", "music_top1", "v0_hp",
        "S_DPW_beta1", "S_DPW_beta_full",
        "DP_MVDR", "DP_MUSIC",
        "DPW_candidate_union", "DPW_FS_DOA_full",
    ]

    rows = []
    beta_rows = []

    rt_set = set([round(float(v), 6) for v in args.rt60_values])
    meta = meta[meta["rt60"].round(6).isin(rt_set)]
    if args.max_samples > 0:
        meta = meta.head(int(args.max_samples)).copy()

    for rt60, md in meta.groupby("rt60"):
        gt_map = {k: [] for k in method_names}
        est_map = {k: [] for k in method_names}
        beta_stats = []

        for _, r in md.iterrows():
            sid = r.sample_id
            feat = np.load(ds / "features" / f"{sid}.npz", allow_pickle=False)
            az_grid_full = feat["az_grid_deg"].astype(np.float64)
            az_sel = np.arange(0, az_grid_full.size, max(1, args.az_step), dtype=np.int32)
            az_grid = az_grid_full[az_sel]
            valid = feat["valid_frame_mask"].astype(bool)
            p_music_t = feat["P_MUSIC"]
            p_mvdr_t = feat["P_MVDR"]
            gt_t = feat["gt_az_deg"].astype(np.float64)
            f_low = float(r.f_low)
            f_high = float(r.f_high)
            c = float(r.sound_speed)

            audio = np.load(ds / "raw_audio" / f"{sid}.npy")  # [M,N]
            freqs, X = stft_multich(audio, fs=args.fs, nperseg=args.nperseg, hop=args.hop)
            T = min(X.shape[2], p_music_t.shape[0], gt_t.shape[0], valid.shape[0])

            b_all = compute_beta(X[:, :, :T], pairs, beta_min=args.beta_min)
            beta_full = b_all["full"]
            beta_stats.append((np.mean(beta_full), np.min(beta_full), np.max(beta_full), np.mean(beta_full <= args.beta_min + 1e-9)))

            valid_idx = np.where(valid[:T])[0]
            if valid_idx.size == 0:
                continue
            gt = float(np.median(gt_t[valid_idx]))
            pm = normalize01(np.mean(p_music_t[valid_idx], axis=0)[az_sel])
            pv = normalize01(np.mean(p_mvdr_t[valid_idx], axis=0)[az_sel])
            est_map["music_top1"].append(float(az_grid[int(np.argmax(pm))])); gt_map["music_top1"].append(gt)
            est_map["mvdr_top1"].append(float(az_grid[int(np.argmax(pv))])); gt_map["mvdr_top1"].append(gt)
            est_map["v0_hp"].append(hp_pick(pm, pv, az_grid)); gt_map["v0_hp"].append(gt)

            Xt = X[:, :, valid_idx]
            b1 = b_all["beta1"][:, valid_idx]
            bf = b_all["full"][:, valid_idx]

            s1 = s_dpw_spectrum(Xt, freqs, az_grid, mic_xyz, pairs, b1, f_low, f_high, c)
            sf = s_dpw_spectrum(Xt, freqs, az_grid, mic_xyz, pairs, bf, f_low, f_high, c)

            est_map["S_DPW_beta1"].append(float(az_grid[int(np.argmax(s1))])); gt_map["S_DPW_beta1"].append(gt)
            est_map["S_DPW_beta_full"].append(float(az_grid[int(np.argmax(sf))])); gt_map["S_DPW_beta_full"].append(gt)

            dp_mvdr, dp_music = dp_cov_spectra(Xt, freqs, az_grid, mic_xyz, bf, f_low, f_high, c, freq_decim=args.freq_decim)
            est_map["DP_MVDR"].append(float(az_grid[int(np.argmax(dp_mvdr))])); gt_map["DP_MVDR"].append(gt)
            est_map["DP_MUSIC"].append(float(az_grid[int(np.argmax(dp_music))])); gt_map["DP_MUSIC"].append(gt)

            idxs = []
            idxs += topk_from_spec(sf, args.k).tolist()
            idxs += topk_from_spec(dp_mvdr, args.k).tolist()
            idxs += topk_from_spec(dp_music, args.k).tolist()

            # fixed 5 subbands
            subbands = [(200, 500), (500, 900), (900, 1400), (1400, 2000), (2000, 3000)]
            f_high_eff = min(f_high, 3000.0)
            for b_lo, b_hi in subbands:
                lo = max(float(b_lo), f_low)
                hi = min(float(b_hi), f_high_eff)
                if hi - lo < 20:
                    continue
                sb = s_dpw_spectrum(Xt, freqs, az_grid, mic_xyz, pairs, bf, lo, hi, c)
                idxs += topk_from_spec(sb, max(2, args.k // 2)).tolist()

            idxs = dedup_idxs(idxs, az_grid, merge_deg=3.0)
            if not idxs:
                idxs = [int(np.argmax(sf))]

            # candidate union score by S_DPW_full + prominence on full spectrum
            prom_peaks, _ = find_peaks(sf, distance=4)
            prom_lookup = {}
            if prom_peaks.size > 0:
                pr = peak_prominences(sf, prom_peaks)[0]
                prn = normalize01(pr)
                for pi, pidx in enumerate(prom_peaks):
                    prom_lookup[int(pidx)] = float(prn[pi])

            best_idx = idxs[0]
            best_score = -1e9
            for idx in idxs:
                sc = float(sf[idx]) + float(prom_lookup.get(int(idx), 0.0))
                if sc > best_score:
                    best_score = sc
                    best_idx = int(idx)

            est_union = float(az_grid[best_idx])
            est_map["DPW_candidate_union"].append(est_union); gt_map["DPW_candidate_union"].append(gt)

            est_refined = local_refine(est_union, Xt, freqs, mic_xyz, pairs, bf, f_low, f_high, c)
            est_map["DPW_FS_DOA_full"].append(est_refined); gt_map["DPW_FS_DOA_full"].append(gt)

            for bname in ["beta1", "activity", "coherence", "rank1", "full"]:
                bb = b_all[bname][:, valid_idx]
                s = s_dpw_spectrum(Xt, freqs, az_grid, mic_xyz, pairs, bb, f_low, f_high, c)
                est_local = float(az_grid[int(np.argmax(s))])
                m = eval_metrics([gt], [est_local])
                beta_rows.append({"rt60": float(rt60), "sample_id": sid, "beta_variant": bname, **m})

        for method in method_names:
            if gt_map[method]:
                m = eval_metrics(gt_map[method], est_map[method])
                rows.append({"rt60": float(rt60), "method": method, **m})

        if beta_stats:
            arr = np.asarray(beta_stats, dtype=np.float64)
            rows.append({
                "rt60": float(rt60),
                "method": "beta_full_stats",
                "MAE": float(np.mean(arr[:, 0])),
                "RMSE": float(np.mean(arr[:, 1])),
                "Acc@5": float(np.mean(arr[:, 2])),
                "GrossErr@20": float(np.mean(arr[:, 3])),
            })

    out_df = pd.DataFrame(rows).sort_values(["rt60", "method"]) 
    out_df.to_csv(args.out_csv, index=False)

    beta_df = pd.DataFrame(beta_rows)
    if not beta_df.empty:
        beta_agg = beta_df.groupby(["rt60", "beta_variant"], as_index=False).agg({"MAE": "mean", "RMSE": "mean", "Acc@5": "mean", "GrossErr@20": "mean"})
    else:
        beta_agg = beta_df
    beta_agg.to_csv(args.out_beta_csv, index=False)

    print(args.out_csv)
    print(out_df.to_string(index=False))
    print(args.out_beta_csv)
    print(beta_agg.to_string(index=False))
    print(args.out_pair_csv)


if __name__ == "__main__":
    main()
