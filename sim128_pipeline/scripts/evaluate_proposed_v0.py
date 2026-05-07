from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_prominences


def circ_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(((a - b + 180.0) % 360.0) - 180.0)


def normalize(v: np.ndarray) -> np.ndarray:
    mn, mx = float(np.min(v)), float(np.max(v))
    if mx <= mn:
        return np.zeros_like(v)
    return (v - mn) / (mx - mn)


def top1(s: np.ndarray, az: np.ndarray) -> float:
    return float(az[int(np.argmax(s))])


def agreement_score(cand_idx: int, p_music: np.ndarray, p_mvdr: np.ndarray) -> float:
    i_m = int(np.argmax(p_music))
    i_v = int(np.argmax(p_mvdr))
    d = min((cand_idx - i_m) % len(p_music), (i_m - cand_idx) % len(p_music))
    d2 = min((cand_idx - i_v) % len(p_music), (i_v - cand_idx) % len(p_music))
    return float(np.exp(-(d + d2) / 20.0))


def freq_consistency_proxy(cand_idx: int, p_music: np.ndarray, p_mvdr: np.ndarray) -> float:
    # proxy: candidate should survive local smoothing scales in both spectra
    def local_score(p):
        L = len(p)
        k = [1, 2, 4]
        vals = []
        for kk in k:
            idx = [(cand_idx + t) % L for t in range(-kk, kk + 1)]
            vals.append(float(np.mean(p[idx])))
        vals = np.array(vals)
        vals = vals / (np.max(p) + 1e-8)
        return float(np.mean(vals))
    return 0.5 * local_score(p_music) + 0.5 * local_score(p_mvdr)


def proposed_pick_height_prom(p_music: np.ndarray, p_mvdr: np.ndarray, az_grid: np.ndarray) -> tuple[float, dict]:
    avg = normalize(0.5 * p_music + 0.5 * p_mvdr)
    pk, _ = find_peaks(avg, distance=4)
    if pk.size == 0:
        return float(az_grid[int(np.argmax(avg))]), {"agreement": 0.0, "freq_consistency": 0.0}

    prom = peak_prominences(avg, pk)[0]
    prom_n = normalize(prom)

    best_sc = -1e9
    best_idx = int(pk[np.argmax(avg[pk])])
    for j, idx in enumerate(pk):
        peak_h = float(avg[idx])
        pr = float(prom_n[j])
        fc = freq_consistency_proxy(int(idx), p_music, p_mvdr)
        ag = agreement_score(int(idx), p_music, p_mvdr)
        sc = peak_h + pr
        if sc > best_sc:
            best_sc = sc
            best_idx = int(idx)
    return float(az_grid[best_idx]), {"agreement": float(ag), "freq_consistency": float(fc)}


def metrics(gt: np.ndarray, est: np.ndarray) -> dict:
    e = circ_diff(est, gt)
    return {
        "MAE": float(np.mean(e)),
        "RMSE": float(np.sqrt(np.mean(e**2))),
        "Acc@5": float(np.mean((e <= 5).astype(np.float32))),
        "GrossErr@20": float(np.mean((e > 20).astype(np.float32))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default=r"D:/sim128_results/benchmark_rt60_sweep_v2_continuous")
    ap.add_argument("--out_csv", type=str, default=r"D:/sim128_results/proposed_v0_cont_rt60_metrics.csv")
    args = ap.parse_args()

    ds = Path(args.data_dir)
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(ds / "metadata.csv")
    rows = []
    per = []

    for rt60, md in meta.groupby("rt60"):
        gt_all = {k: [] for k in ["mvdr_top1", "music_top1", "avg_top1", "proposed_v0_hp"]}
        est_all = {k: [] for k in ["mvdr_top1", "music_top1", "avg_top1", "proposed_v0_hp"]}

        for _, r in md.iterrows():
            sid = r.sample_id
            feat = np.load(ds / "features" / f"{sid}.npz", allow_pickle=False)
            az = feat["az_grid_deg"]
            valid = feat["valid_frame_mask"].astype(bool) if "valid_frame_mask" in feat else np.ones((feat["P_MUSIC"].shape[0],), dtype=bool)
            gt = feat["gt_az_deg"].astype(np.float32)

            for t in range(feat["P_MUSIC"].shape[0]):
                if not valid[t]:
                    continue
                pm = normalize(feat["P_MUSIC"][t])
                pv = normalize(feat["P_MVDR"][t])
                pa = normalize(0.5 * pm + 0.5 * pv)

                est_m = top1(pm, az)
                est_v = top1(pv, az)
                est_a = top1(pa, az)
                est_p, aux = proposed_pick_height_prom(pm, pv, az)

                gt_t = float(gt[t])
                gt_all["music_top1"].append(gt_t); est_all["music_top1"].append(est_m)
                gt_all["mvdr_top1"].append(gt_t); est_all["mvdr_top1"].append(est_v)
                gt_all["avg_top1"].append(gt_t); est_all["avg_top1"].append(est_a)
                gt_all["proposed_v0_hp"].append(gt_t); est_all["proposed_v0_hp"].append(est_p)

            # per-sample on valid
            for name in ["music_top1", "mvdr_top1", "avg_top1", "proposed_v0_hp"]:
                if len(est_all[name]) == 0:
                    continue

        for name in ["music_top1", "mvdr_top1", "avg_top1", "proposed_v0_hp"]:
            g = np.asarray(gt_all[name], dtype=np.float32)
            e = np.asarray(est_all[name], dtype=np.float32)
            if g.size == 0:
                continue
            m = metrics(g, e)
            rows.append({"rt60": float(rt60), "method": name, **m})

    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(out)
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
