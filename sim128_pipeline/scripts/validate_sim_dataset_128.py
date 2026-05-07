"""Validate sim dataset structure/leakage and export baseline metrics table.

Baselines from same dataset:
- Raw SRP-PHAT (approximated by P_CBF fallback if X absent)
- SRP + KF (scalar alpha-beta smoothing on angle)
- MUSIC
- MUSIC + KF
- MVDR

Output CSV columns:
MAE, RMSE, TrackLoss, Jitter, ReacqTime
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def circ_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(((a - b + 180.0) % 360.0) - 180.0)


def estimate_from_spectrum(spec: np.ndarray, az_grid: np.ndarray) -> np.ndarray:
    idx = np.argmax(spec, axis=1)
    return az_grid[idx]


def smooth_track_kf_like(z: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    x = np.zeros_like(z)
    x[0] = z[0]
    for i in range(1, len(z)):
        pred = x[i - 1]
        innovation = ((z[i] - pred + 180.0) % 360.0) - 180.0
        x[i] = pred + alpha * innovation
        x[i] = ((x[i] + 180.0) % 360.0) - 180.0
    return x


def metrics(gt: np.ndarray, est: np.ndarray) -> Dict[str, float]:
    e = circ_diff(est, gt)
    mae = float(np.mean(e))
    rmse = float(np.sqrt(np.mean(e**2)))
    loss_mask = e > 20.0
    track_loss = float(np.mean(loss_mask.astype(np.float32)))

    de = np.diff(est)
    de = ((de + 180.0) % 360.0) - 180.0
    jitter = float(np.std(de)) if de.size else 0.0

    # reacq time: after each lost frame, number of frames until error<=10
    reacq_times = []
    i = 0
    while i < len(e):
        if e[i] > 20.0:
            j = i
            while j < len(e) and e[j] > 10.0:
                j += 1
            reacq_times.append(j - i)
            i = j
        else:
            i += 1
    reacq = float(np.mean(reacq_times)) if reacq_times else 0.0

    return {
        "MAE": mae,
        "RMSE": rmse,
        "TrackLoss": track_loss,
        "Jitter": jitter,
        "ReacqTime": reacq,
    }


def load_split_files(root: Path, split: str) -> List[Path]:
    return sorted((root / split).glob("*.npz"))


def check_structure(npz_path: Path) -> Tuple[bool, str]:
    d = np.load(npz_path, allow_pickle=False)
    required = ["P_CBF", "P_MVDR", "P_MUSIC", "RE_CPS", "IM_CPS", "IPD", "gt_az_deg", "az_grid_deg"]
    for k in required:
        if k not in d:
            return False, f"missing key: {k}"
    t = d["P_CBF"].shape[0]
    if d["P_MVDR"].shape[0] != t or d["P_MUSIC"].shape[0] != t or d["gt_az_deg"].shape[0] != t:
        return False, "time length mismatch among spectra/gt"
    return True, "ok"


def main() -> None:
    p = argparse.ArgumentParser(description="Validate sim dataset and export baseline metrics")
    p.add_argument("--root", type=str, default="paper_rebuild_framework")
    p.add_argument("--dataset_dir", type=str, default="data/sim_dataset_128_v1")
    p.add_argument("--out_csv", type=str, default="results/tables/sim_baseline_metrics.csv")
    p.add_argument("--strict", action="store_true", default=False)
    args = p.parse_args()

    root = Path(args.root).resolve()
    ds_root = (root / args.dataset_dir).resolve()
    out_csv = (root / args.out_csv).resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # leakage check by room_id if available
    split_rooms: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    split_files: Dict[str, List[Path]] = {s: load_split_files(ds_root, s) for s in ["train", "val", "test"]}

    for s, files in split_files.items():
        for fp in files:
            d = np.load(fp, allow_pickle=False)
            rid = str(d["room_id"][0]) if "room_id" in d else fp.stem
            split_rooms[s].add(rid)

    overlap_tv = split_rooms["train"].intersection(split_rooms["val"])
    overlap_tt = split_rooms["train"].intersection(split_rooms["test"])
    overlap_vt = split_rooms["val"].intersection(split_rooms["test"])
    if args.strict and (overlap_tv or overlap_tt or overlap_vt):
        raise RuntimeError("Room leakage detected across splits")

    # structure checks
    bad = []
    for s, files in split_files.items():
        for fp in files:
            ok, msg = check_structure(fp)
            if not ok:
                bad.append((str(fp), msg))
    if bad and args.strict:
        raise RuntimeError(f"Structure check failed: {bad[:3]}")

    rows = []
    for split, files in split_files.items():
        # aggregate sequences
        gt_all = []
        est_raw = []
        est_raw_kf = []
        est_music = []
        est_music_kf = []
        est_mvdr = []

        for fp in files:
            d = np.load(fp, allow_pickle=False)
            az = d["az_grid_deg"].astype(np.float32)
            gt = d["gt_az_deg"].astype(np.float32)
            p_cbf = d["P_CBF"].astype(np.float32)
            p_music = d["P_MUSIC"].astype(np.float32)
            p_mvdr = d["P_MVDR"].astype(np.float32)
            if "X" in d:
                p_raw = d["X"][:, 0, :].astype(np.float32)
            else:
                p_raw = p_cbf

            z_raw = estimate_from_spectrum(p_raw, az)
            z_music = estimate_from_spectrum(p_music, az)
            z_mvdr = estimate_from_spectrum(p_mvdr, az)

            gt_all.append(gt)
            est_raw.append(z_raw)
            est_raw_kf.append(smooth_track_kf_like(z_raw))
            est_music.append(z_music)
            est_music_kf.append(smooth_track_kf_like(z_music))
            est_mvdr.append(z_mvdr)

        if not gt_all:
            continue

        gt_cat = np.concatenate(gt_all)
        raw_cat = np.concatenate(est_raw)
        raw_kf_cat = np.concatenate(est_raw_kf)
        music_cat = np.concatenate(est_music)
        music_kf_cat = np.concatenate(est_music_kf)
        mvdr_cat = np.concatenate(est_mvdr)

        baselines = {
            "Raw SRP-PHAT": raw_cat,
            "SRP + KF": raw_kf_cat,
            "MUSIC": music_cat,
            "MUSIC + KF": music_kf_cat,
            "MVDR": mvdr_cat,
        }
        for name, est in baselines.items():
            m = metrics(gt_cat, est)
            rows.append({"split": split, "method": name, **m})

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "method", "MAE", "RMSE", "TrackLoss", "Jitter", "ReacqTime"])
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "dataset_root": str(ds_root),
        "files": {k: len(v) for k, v in split_files.items()},
        "room_overlap": {
            "train_val": sorted(list(overlap_tv)),
            "train_test": sorted(list(overlap_tt)),
            "val_test": sorted(list(overlap_vt)),
        },
        "bad_files": bad,
        "metrics_csv": str(out_csv),
    }
    report_path = out_csv.with_suffix(".json")
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Validation done. CSV: {out_csv}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
