from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_prominences


def normalize(v: np.ndarray) -> np.ndarray:
    mn, mx = float(np.min(v)), float(np.max(v))
    if mx <= mn:
        return np.zeros_like(v)
    return (v - mn) / (mx - mn)


def circ_err_deg(est: np.ndarray, gt: float) -> np.ndarray:
    return np.abs(((est - gt + 180.0) % 360.0) - 180.0)


def topk_indices(spec: np.ndarray, k: int, min_dist: int = 4) -> np.ndarray:
    p, _ = find_peaks(spec, distance=min_dist)
    if p.size == 0:
        p = np.array([int(np.argmax(spec))], dtype=np.int64)
    ord_idx = np.argsort(spec[p])[::-1]
    p = p[ord_idx]
    return p[: min(k, p.size)]


def hp_topk(pm: np.ndarray, pv: np.ndarray, k: int) -> np.ndarray:
    avg = normalize(0.5 * pm + 0.5 * pv)
    p, _ = find_peaks(avg, distance=4)
    if p.size == 0:
        return np.array([int(np.argmax(avg))], dtype=np.int64)
    prom = peak_prominences(avg, p)[0]
    prom = normalize(prom)
    sc = avg[p] + prom
    ord_idx = np.argsort(sc)[::-1]
    p = p[ord_idx]
    return p[: min(k, p.size)]


def band_spectrum_from_cps(re_cps: np.ndarray, im_cps: np.ndarray, pair_idx: np.ndarray, az_grid: np.ndarray, mic_xy: np.ndarray, freq_bins: np.ndarray, c: float, band: tuple[float, float]) -> np.ndarray:
    # GCC-like surrogate from CPS and steering phase, using selected band.
    f1, f2 = band
    mk = (freq_bins >= f1) & (freq_bins <= f2)
    if np.count_nonzero(mk) < 2:
        mk = np.ones_like(freq_bins, dtype=bool)
    C = re_cps[:, mk] + 1j * im_cps[:, mk]
    ff = freq_bins[mk]

    out = np.zeros((az_grid.size,), dtype=np.float64)
    for ai, az in enumerate(az_grid):
        u = np.array([math.cos(math.radians(float(az))), math.sin(math.radians(float(az))), 0.0], dtype=np.float64)
        s = 0.0 + 0.0j
        for p, (i, j) in enumerate(pair_idx):
            tau = -np.dot(mic_xy[i] - mic_xy[j], u) / c
            ph = np.exp(1j * 2.0 * np.pi * ff * tau)
            s += np.sum(C[p, :] * ph)
        out[ai] = np.abs(s)
    return normalize(out)




def band_cbf_from_frame(seg: np.ndarray, fs: int, mic_xy: np.ndarray, az_grid: np.ndarray, c: float, band: tuple[float, float]) -> np.ndarray:
    f1, f2 = band
    nfft = 1 << int(math.ceil(math.log2(max(256, seg.shape[0]))))
    X = np.fft.rfft(seg * np.hanning(seg.shape[0])[:, None], n=nfft, axis=0)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    mk = (freqs >= f1) & (freqs <= f2)
    if np.count_nonzero(mk) < 2:
        mk = freqs > 0
    Xf = X[mk, :]
    ff = freqs[mk]
    m = seg.shape[1]
    R = np.zeros((m, m), dtype=np.complex128)
    for k in range(Xf.shape[0]):
        v = Xf[k, :][:, None]
        R += v @ v.conj().T
    R /= max(1, Xf.shape[0])

    out = np.zeros((az_grid.size,), dtype=np.float64)
    fref = float(np.median(ff)) if ff.size else 1000.0
    for ai, az in enumerate(az_grid):
        u = np.array([math.cos(math.radians(float(az))), math.sin(math.radians(float(az))), 0.0], dtype=np.float64)
        tau = -(mic_xy @ u) / c
        a = np.exp(-1j * 2.0 * np.pi * fref * tau)[:, None]
        out[ai] = np.real((a.conj().T @ R @ a)[0, 0])
    return normalize(out)

def dedup_candidates(indices: list[int], az_grid: np.ndarray, merge_deg: float = 3.0) -> list[int]:
    uniq = []
    for idx in indices:
        az = float(az_grid[idx])
        keep = True
        for u in uniq:
            da = abs(((az - float(az_grid[u]) + 180) % 360) - 180)
            if da <= merge_deg:
                keep = False
                break
        if keep:
            uniq.append(idx)
    return uniq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default=r"D:/sim128_results/benchmark_rt60_sweep_v2_continuous")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out_csv", type=str, default=r"D:/sim128_results/oracle_union_candidate_cont_rt60.csv")
    ap.add_argument("--mic_geom", type=str, default=r"D:/sim128_results/benchmark_rt60_sweep_v2_continuous/array_geometry.npy")
    ap.add_argument("--sound_speed", type=float, default=343.0)
    args = ap.parse_args()

    ds = Path(args.data_dir)
    meta = pd.read_csv(ds / "metadata.csv")
    mic = np.load(args.mic_geom)

    rows = []
    for rt60, md in meta.groupby("rt60"):
        rec = {3: {5: [], 10: [], 20: []}, 5: {5: [], 10: [], 20: []}, 10: {5: [], 10: [], 20: []}}
        mae = {3: [], 5: [], 10: []}

        for _, r in md.iterrows():
            d = np.load(ds / "features" / f"{r.sample_id}.npz", allow_pickle=False)
            az = d["az_grid_deg"]
            gt = d["gt_az_deg"]
            valid = d["valid_frame_mask"].astype(bool)
            # bands: low/mid/high
            fmin, fmax = 200.0, 3000.0
            bands = [
                (fmin, fmin + (fmax - fmin) / 3),
                (fmin + (fmax - fmin) / 3, fmin + 2 * (fmax - fmin) / 3),
                (fmin + 2 * (fmax - fmin) / 3, fmax),
            ]
            audio = np.load(ds / "raw_audio" / f"{r.sample_id}.npy").T
            centers = np.arange(128, audio.shape[0] - 128, 256, dtype=np.int64)

            T = d["P_MUSIC"].shape[0]
            for t in range(T):
                if not valid[t]:
                    continue
                pm = normalize(d["P_MUSIC"][t])
                pv = normalize(d["P_MVDR"][t])
                pc = normalize(d["P_CBF"][t])
                ph = hp_topk(pm, pv, args.k)

                idxs = []
                idxs += topk_indices(pc, args.k).tolist()
                idxs += topk_indices(pm, args.k).tolist()
                idxs += topk_indices(pv, args.k).tolist()
                idxs += ph.tolist()

                # per-frequency-band spectrum candidates
                # per-frequency-band candidates from raw frame CBF (fallback when CPS is unavailable)
                c0 = int(centers[min(t, len(centers)-1)])
                i1 = c0 - 128
                seg = audio[i1:i1 + 256, :]
                for b in bands:
                    sb = band_cbf_from_frame(seg, 8000, mic, az, args.sound_speed, b)
                    idxs += topk_indices(sb, args.k).tolist()

                idxs = dedup_candidates(idxs, az, merge_deg=3.0)
                gtaz = float(gt[t])
                cands = np.array([float(az[i]) for i in idxs], dtype=np.float32)
                if cands.size == 0:
                    continue
                err = circ_err_deg(cands, gtaz)

                for K in [3, 5, 10]:
                    Kuse = min(K, err.size)
                    e_sorted = np.sort(err)[:Kuse]
                    best = float(np.min(e_sorted))
                    mae[K].append(best)
                    for th in [5, 10, 20]:
                        rec[K][th].append(1.0 if best <= th else 0.0)

        for K in [3, 5, 10]:
            rows.append({
                "rt60": float(rt60),
                "K": K,
                "oracle_MAE": float(np.mean(mae[K])) if mae[K] else np.nan,
                "Recall@5": float(np.mean(rec[K][5])) if rec[K][5] else np.nan,
                "Recall@10": float(np.mean(rec[K][10])) if rec[K][10] else np.nan,
                "Recall@20": float(np.mean(rec[K][20])) if rec[K][20] else np.nan,
            })

    out = pd.DataFrame(rows).sort_values(["rt60", "K"])
    out.to_csv(args.out_csv, index=False)
    print(args.out_csv)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
