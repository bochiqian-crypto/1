"""Generate synthetic tracking dataset (tracking_dataset_v1) with dynamic azimuth trajectories.

Output fields per sequence NPZ:
- P_CBF, P_MVDR, P_MUSIC: [T, A]
- RE_CPS, IM_CPS, IPD: [T, P, F]
- gt_az_deg: [T]
- Y_vonmises: [T, A]
- optional legacy X/Y
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np
import pyroomacoustics as pra

from scripts.generate_pyroom_nn_dataset import (
    build_pairs,
    compute_cps_ipd_features,
    compute_spatial_spectra,
    load_locata_dicit_geometry,
    make_von_mises_label,
    pink_like_noise,
)


def add_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    p_sig = np.mean(x**2)
    p_noise = p_sig / (10 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(max(p_noise, 1e-12)), size=x.shape).astype(np.float32)
    return x + noise


def generate_traj(n_frames: int, rng: np.random.Generator, mode: str) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n_frames, dtype=np.float64)
    if mode == "linear":
        a0 = rng.uniform(-140, 140)
        a1 = np.clip(a0 + rng.uniform(-90, 90), -179, 179)
        traj = a0 + (a1 - a0) * t
    elif mode == "sine":
        c = rng.uniform(-90, 90)
        amp = rng.uniform(10, 60)
        f = rng.uniform(0.5, 2.0)
        traj = c + amp * np.sin(2.0 * np.pi * f * t)
    else:
        a0 = rng.uniform(-160, 160)
        v1 = rng.uniform(-80, 80)
        v2 = rng.uniform(-80, 80)
        mid = int(0.5 * n_frames)
        traj = np.zeros((n_frames,), dtype=np.float64)
        traj[:mid] = a0 + v1 * t[:mid]
        traj[mid:] = traj[mid - 1] + v2 * (t[mid:] - t[mid])
    return np.clip(traj, -179.0, 179.0).astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate tracking_dataset_v1")
    p.add_argument("--root", type=str, default="paper_rebuild_framework")
    p.add_argument("--out_dir", type=str, default="data/tracking_dataset_v1")
    p.add_argument("--ref_prepared", type=str, default="data/prepared/locata/locata_dev_task3_recording1_dicit.mat")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--fs", type=int, default=16000)
    p.add_argument("--duration_sec", type=float, default=6.0)
    p.add_argument("--frame_len", type=int, default=1024)
    p.add_argument("--hop_len", type=int, default=256)
    p.add_argument("--freq_low", type=float, default=200.0)
    p.add_argument("--freq_high", type=float, default=3000.0)
    p.add_argument("--az_bins", type=int, default=360)
    p.add_argument("--kappa", type=float, default=25.0)
    p.add_argument("--nfft_feat", type=int, default=512)
    p.add_argument("--diagonal_loading", type=float, default=1e-3)
    p.add_argument("--n_train", type=int, default=60)
    p.add_argument("--n_val", type=int, default=10)
    p.add_argument("--n_test", type=int, default=10)
    p.add_argument("--traj_mode", type=str, default="mixed", choices=["linear", "sine", "piecewise", "mixed"])
    p.add_argument("--export_legacy_xy", action="store_true", default=False)
    p.add_argument("--overwrite", action="store_true", default=False)
    args = p.parse_args()

    root = Path(args.root).resolve()
    out_dir = (root / args.out_dir).resolve()
    ref_prepared = (root / args.ref_prepared).resolve()
    rng = np.random.default_rng(args.seed)
    az_grid_deg = np.linspace(-180.0, 180.0, args.az_bins, endpoint=False, dtype=np.float32)
    mic_rel = load_locata_dicit_geometry(ref_prepared)
    pairs = build_pairs(mic_rel.shape[0])

    plan = {"train": args.n_train, "val": args.n_val, "test": args.n_test}
    manifest: Dict[str, object] = {"config": vars(args), "splits": {}}

    for split, n_seq in plan.items():
        split_dir = out_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        if args.overwrite:
            for f in split_dir.glob("*.npz"):
                f.unlink()

        items: List[Dict[str, object]] = []
        for i in range(n_seq):
            seq_id = f"track_{split}_{i:04d}"
            room_id = f"{split}_room_{i:04d}"
            out_file = split_dir / f"{seq_id}.npz"

            n_samples = int(args.duration_sec * args.fs)
            room_dim = np.array([rng.uniform(3.5, 8.0), rng.uniform(3.5, 8.0), rng.uniform(2.5, 3.8)], dtype=np.float64)
            rt60 = float(rng.uniform(0.1, 1.0))
            e_abs, max_order = pra.inverse_sabine(max(1e-3, rt60), room_dim)
            room = pra.ShoeBox(room_dim, fs=args.fs, materials=pra.Material(e_abs), max_order=max_order)

            center = np.array([rng.uniform(1.0, room_dim[0] - 1.0), rng.uniform(1.0, room_dim[1] - 1.0), 1.5], dtype=np.float64)
            mic_global = (mic_rel + center[None, :]).T
            room.add_microphone_array(mic_global)

            sig = pink_like_noise(n_samples, rng)
            traj_mode = args.traj_mode if args.traj_mode != "mixed" else str(rng.choice(["linear", "sine", "piecewise"]))

            frame_centers = np.arange(args.frame_len // 2, n_samples - args.frame_len // 2, args.hop_len, dtype=np.int64)
            gt_az = generate_traj(len(frame_centers), rng, traj_mode)

            # Approx dynamic source as segmented static rendering and overlap-add on microphones.
            # We synthesize each frame independently with shared room/mics for stable labels.
            p_cbf = np.zeros((len(frame_centers), az_grid_deg.size), dtype=np.float32)
            p_mvdr = np.zeros_like(p_cbf)
            p_music = np.zeros_like(p_cbf)
            re_cps_list, im_cps_list, ipd_list = [], [], []
            fsel_ref = None

            # create approximate multichannel signal by directional delays in free field
            c = 343.0
            audio = np.zeros((n_samples, mic_rel.shape[0]), dtype=np.float32)
            src_base = sig.astype(np.float32)
            for k, az in enumerate(gt_az):
                c0 = int(frame_centers[k])
                i1 = c0 - args.frame_len // 2
                i2 = i1 + args.frame_len
                if i1 < 0 or i2 > n_samples:
                    continue
                seg = src_base[i1:i2]
                u = np.array([math.cos(math.radians(float(az))), math.sin(math.radians(float(az))), 0.0], dtype=np.float64)
                for m in range(mic_rel.shape[0]):
                    delay = float((mic_rel[m] @ u) / c)
                    ds = delay * args.fs
                    idx = np.arange(args.frame_len, dtype=np.float64)
                    src_idx = np.clip(idx - ds, 0.0, args.frame_len - 1)
                    shifted = np.interp(src_idx, idx, seg).astype(np.float32)
                    audio[i1:i2, m] += 0.2 * shifted

            audio = add_noise(audio, snr_db=float(rng.uniform(-5, 25)), rng=rng)

            for k, c0 in enumerate(frame_centers):
                i1 = int(c0 - args.frame_len // 2)
                seg = audio[i1 : i1 + args.frame_len, :]
                a, b, csp = compute_spatial_spectra(
                    seg=seg,
                    fs=args.fs,
                    mic_xyz=mic_rel,
                    az_grid_deg=az_grid_deg,
                    freq_low=args.freq_low,
                    freq_high=args.freq_high,
                    sound_speed=343.0,
                    diagonal_loading=args.diagonal_loading,
                )
                p_cbf[k, :] = a
                p_mvdr[k, :] = b
                p_music[k, :] = csp
                re_cps, im_cps, ipd, fsel = compute_cps_ipd_features(
                    seg=seg,
                    fs=args.fs,
                    pairs=pairs,
                    nfft=args.nfft_feat,
                    hop=args.nfft_feat // 2,
                    freq_low=args.freq_low,
                    freq_high=args.freq_high,
                )
                re_cps_list.append(re_cps)
                im_cps_list.append(im_cps)
                ipd_list.append(ipd)
                if fsel_ref is None:
                    fsel_ref = fsel

            y_vm = np.stack([make_von_mises_label(az_grid_deg, float(a), args.kappa) for a in gt_az], axis=0).astype(np.float32)
            data = {
                "P_CBF": p_cbf,
                "P_MVDR": p_mvdr,
                "P_MUSIC": p_music,
                "RE_CPS": np.stack(re_cps_list, axis=0).astype(np.float32),
                "IM_CPS": np.stack(im_cps_list, axis=0).astype(np.float32),
                "IPD": np.stack(ipd_list, axis=0).astype(np.float32),
                "gt_az_deg": gt_az.astype(np.float32),
                "Y_vonmises": y_vm,
                "az_grid_deg": az_grid_deg.astype(np.float32),
                "freq_bins_hz": fsel_ref.astype(np.float32),
                "pair_index": pairs.astype(np.int32),
                "sequence_id": np.array([seq_id]),
                "room_id": np.array([room_id]),
                "meta_json": np.array([json.dumps({"rt60": rt60, "traj_mode": traj_mode}, ensure_ascii=True)]),
            }
            if args.export_legacy_xy:
                data["X"] = p_music[:, None, :].astype(np.float32)
                data["Y"] = y_vm[:, None, :].astype(np.float32)

            np.savez_compressed(out_file, **data)
            items.append({"sequence_id": seq_id, "room_id": room_id, "frames": int(len(gt_az)), "traj_mode": traj_mode})
            print(f"[{split}] {seq_id}: frames={len(gt_az)} mode={traj_mode}")

        manifest["splits"][split] = {"count": len(items), "items": items, "room_ids": [x["room_id"] for x in items]}

    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"Done: {out_dir}")


if __name__ == "__main__":
    main()
