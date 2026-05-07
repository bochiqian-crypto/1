from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np


def circ_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(((a - b + 180.0) % 360.0) - 180.0)


def framewise_minmax(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    xmin = x.min(axis=-1, keepdims=True)
    xmax = x.max(axis=-1, keepdims=True)
    return (x - xmin) / np.maximum(xmax - xmin, eps)


def steering(mic_xyz: np.ndarray, az_deg: float, f_hz: float, c: float) -> np.ndarray:
    az = math.radians(float(az_deg))
    u = np.array([math.cos(az), math.sin(az), 0.0], dtype=np.float64)
    # Arrival from source direction u; propagation to array is -u
    tau = -(mic_xyz @ u) / c
    return np.exp(-1j * 2.0 * np.pi * f_hz * tau)


def estimate_frame(seg: np.ndarray, fs: int, mic_xyz: np.ndarray, az_grid: np.ndarray, f_low: float, f_high: float, c: float, diag_load: float, method: str) -> float:
    nfft = 1 << int(math.ceil(math.log2(max(256, seg.shape[0]))))
    X = np.fft.rfft(seg * np.hanning(seg.shape[0])[:, None], n=nfft, axis=0)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    mask = (freqs >= f_low) & (freqs <= f_high)
    if np.count_nonzero(mask) < 4:
        mask = freqs > 0
    Xf = X[mask, :]
    ff = freqs[mask]

    m = seg.shape[1]
    R = np.zeros((m, m), dtype=np.complex128)
    for k in range(Xf.shape[0]):
        v = Xf[k, :][:, None]
        R += v @ v.conj().T
    R /= max(1, Xf.shape[0])
    R += diag_load * np.trace(R).real / max(1, m) * np.eye(m)

    if method == "music":
        _, V = np.linalg.eigh(R)
        En = V[:, : max(1, m - 1)]
    elif method == "mvdr":
        Rinv = np.linalg.pinv(R)

    fref = float(np.median(ff)) if ff.size else 1000.0
    spec = np.zeros((az_grid.size,), dtype=np.float64)
    for i, az in enumerate(az_grid):
        a = steering(mic_xyz, float(az), fref, c)[:, None]
        ah = a.conj().T
        if method == "cbf":
            spec[i] = np.real((ah @ R @ a)[0, 0])
        elif method == "mvdr":
            spec[i] = 1.0 / max(np.real((ah @ Rinv @ a)[0, 0]), 1e-12)
        elif method == "music":
            spec[i] = 1.0 / max(np.real((ah @ En @ En.conj().T @ a)[0, 0]), 1e-12)
        else:
            raise ValueError(f"unsupported method: {method}")

    spec = framewise_minmax(spec[None, :])[0]
    return float(az_grid[int(np.argmax(spec))])


def static_metrics(gt: np.ndarray, est: np.ndarray, latency_ms: float) -> Dict[str, float]:
    e = circ_diff(est, gt)
    return {
        "MAE": float(np.mean(e)),
        "RMSE": float(np.sqrt(np.mean(e**2))),
        "Acc@5deg": float(np.mean((e <= 5.0).astype(np.float32))),
        "GrossErr@20deg": float(np.mean((e > 20.0).astype(np.float32))),
        "Latency": float(latency_ms),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate controlled benchmark with method-specific static metrics")
    ap.add_argument("--root", type=str, default="paper_rebuild_framework")
    ap.add_argument("--data_dir", type=str, default="data/benchmark_sanity_v1")
    ap.add_argument("--methods", nargs="+", default=["cbf", "music", "mvdr"])
    ap.add_argument("--fs", type=int, default=16000)
    ap.add_argument("--frame_len", type=int, default=1024)
    ap.add_argument("--hop_len", type=int, default=256)
    ap.add_argument("--diag_load", type=float, default=1e-3)
    ap.add_argument("--out_csv", type=str, default="results/tables/benchmark_sanity_v1_metrics.csv")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    data_dir = (root / args.data_dir).resolve()
    out_csv = (root / args.out_csv).resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    mic = np.load(data_dir / "array_geometry.npy")
    with (data_dir / "config.yaml").open("r", encoding="utf-8") as f:
        cfg_lines = f.readlines()
    cfg = {}
    for ln in cfg_lines:
        if ":" in ln:
            k, v = ln.split(":", 1)
            cfg[k.strip()] = v.strip()
    f_low = float(cfg.get("effective_f_low_hz", 200.0))
    f_high = float(cfg.get("effective_f_high_hz", 3000.0))
    d_nn = float(cfg.get("d_nn_m", 0.0))

    with (data_dir / "manifest_train.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    az_grid = None
    results = []
    per_angle = []
    mask_stats = []

    for method in args.methods:
        gt_valid_all, est_valid_all = [], []
        gt_full_all, est_full_all = [], []
        t_total = 0.0
        n_frames_total = 0

        for r in rows:
            sid = r["sample_id"]
            gt = float(r["gt_az_deg"])
            c = float(r["sound_speed"])
            audio = np.load(data_dir / "raw_audio" / f"{sid}.npy").T  # [N,M]
            feat = np.load(data_dir / "features" / f"{sid}.npz", allow_pickle=False)
            if az_grid is None:
                az_grid = feat["az_grid_deg"].astype(np.float32)

            centers = np.arange(args.frame_len // 2, audio.shape[0] - args.frame_len // 2, args.hop_len, dtype=np.int64)
            valid_mask = feat["valid_frame_mask"].astype(bool) if "valid_frame_mask" in feat else np.ones((centers.size,), dtype=bool)
            est_seq = []
            for c0 in centers:
                i1 = int(c0 - args.frame_len // 2)
                seg = audio[i1 : i1 + args.frame_len, :]
                t0 = time.perf_counter()
                az_hat = estimate_frame(seg, args.fs, mic, az_grid, f_low, f_high, c, args.diag_load, method)
                t_total += time.perf_counter() - t0
                est_seq.append(az_hat)

            est_seq = np.asarray(est_seq, dtype=np.float32)
            gt_seq = np.full_like(est_seq, gt)

            est_valid = est_seq[valid_mask]
            gt_valid = gt_seq[valid_mask]
            if est_valid.size == 0:
                continue

            gt_valid_all.append(gt_valid)
            est_valid_all.append(est_valid)
            gt_full_all.append(gt_seq)
            est_full_all.append(est_seq)
            n_frames_total += est_seq.size

            e_valid = float(np.mean(circ_diff(est_valid, gt_valid)))
            e_full = float(np.mean(circ_diff(est_seq, gt_seq)))
            mean_pred_valid = float(np.mean(est_valid))
            mean_pred_full = float(np.mean(est_seq))
            per_angle.append({
                "method": method,
                "sample_id": sid,
                "gt_az_deg": gt,
                "pred_mean_valid": mean_pred_valid,
                "pred_mean_full": mean_pred_full,
                "MAE_valid": e_valid,
                "MAE_full": e_full,
            })
            mask_stats.append({
                "sample_id": sid,
                "method": method,
                "n_frames": int(est_seq.size),
                "n_valid_frames": int(est_valid.size),
                "valid_ratio": float(est_valid.size / max(1, est_seq.size)),
            })

        gtv = np.concatenate(gt_valid_all) if gt_valid_all else np.array([], dtype=np.float32)
        estv = np.concatenate(est_valid_all) if est_valid_all else np.array([], dtype=np.float32)
        gtf = np.concatenate(gt_full_all) if gt_full_all else np.array([], dtype=np.float32)
        estf = np.concatenate(est_full_all) if est_full_all else np.array([], dtype=np.float32)

        lat_ms = 1000.0 * t_total / max(1, n_frames_total)
        mv = static_metrics(gtv, estv, lat_ms)
        mf = static_metrics(gtf, estf, lat_ms)

        results.append({"method": method, "scope": "valid", **mv})
        results.append({"method": method, "scope": "full", **mf})
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "scope", "MAE", "RMSE", "Acc@5deg", "GrossErr@20deg", "Latency"])
        w.writeheader()
        w.writerows(results)

    per_angle_csv = out_csv.with_name(out_csv.stem + "_per_angle.csv")
    with per_angle_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "sample_id", "gt_az_deg", "pred_mean_valid", "pred_mean_full", "MAE_valid", "MAE_full"])
        w.writeheader()
        w.writerows(per_angle)

    mask_csv = out_csv.with_name(out_csv.stem + "_mask_stats.csv")
    with mask_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "method", "n_frames", "n_valid_frames", "valid_ratio"])
        w.writeheader()
        w.writerows(mask_stats)

    report = {
        "data_dir": str(data_dir),
        "d_nn_m": d_nn,
        "effective_f_low_hz": f_low,
        "effective_f_high_hz": f_high,
        "methods": args.methods,
        "metrics_csv": str(out_csv),
        "per_angle_csv": str(per_angle_csv),
        "mask_stats_csv": str(mask_csv),
    }
    with out_csv.with_suffix(".json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"d_nn={d_nn:.6f} m, band=[{f_low:.1f},{f_high:.1f}] Hz")
    print(f"metrics: {out_csv}")
    print(f"per-angle: {per_angle_csv}")
    print(f"mask-stats: {mask_csv}")


if __name__ == "__main__":
    main()
